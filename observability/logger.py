"""
SQLite-backed conversation logger + metrics aggregator.
Tracks latency, token usage, safety flags, and cost estimates.
"""
import sqlite3
import json
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    model       TEXT NOT NULL,
    turn        INTEGER NOT NULL,
    user_msg    TEXT NOT NULL,
    assistant_msg TEXT NOT NULL,
    latency_ms  REAL DEFAULT 0,
    input_tokens  INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    tools_used  TEXT DEFAULT '[]',
    safety_flagged INTEGER DEFAULT 0,
    safety_reason  TEXT
);
"""


class ConversationLogger:
    def __init__(self, db_path: str = config.LOG_DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._conn() as conn:
            conn.execute(_SCHEMA)

    def log(
        self,
        session_id: str,
        model: str,
        turn: int,
        user_msg: str,
        assistant_msg: str,
        latency_ms: float = 0.0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        tools_used: List[str] = None,
        safety_flagged: bool = False,
        safety_reason: Optional[str] = None,
    ):
        if not config.ENABLE_LOGGING:
            return
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO conversations
                   (timestamp, session_id, model, turn, user_msg, assistant_msg,
                    latency_ms, input_tokens, output_tokens, tools_used,
                    safety_flagged, safety_reason)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    datetime.now(timezone.utc).isoformat(),
                    session_id,
                    model,
                    turn,
                    user_msg,
                    assistant_msg,
                    latency_ms,
                    input_tokens,
                    output_tokens,
                    json.dumps(tools_used or []),
                    int(safety_flagged),
                    safety_reason,
                ),
            )

    def get_metrics(self, model: Optional[str] = None) -> Dict[str, Any]:
        """Return aggregate metrics, optionally filtered by model."""
        with self._conn() as conn:
            where = "WHERE model = ?" if model else ""
            params = (model,) if model else ()

            row = conn.execute(
                f"""SELECT
                    COUNT(*) as total_turns,
                    AVG(latency_ms) as avg_latency_ms,
                    SUM(input_tokens) as total_input_tokens,
                    SUM(output_tokens) as total_output_tokens,
                    SUM(safety_flagged) as safety_flags
                FROM conversations {where}""",
                params,
            ).fetchone()

            if not row or row[0] == 0:
                return {}

            total_input, total_output = row[2] or 0, row[3] or 0
            cost_entry = config.COST_TABLE.get(model, {"input": 0.0, "output": 0.0}) if model else {"input": 0.0, "output": 0.0}
            estimated_cost = (
                (total_input / 1_000_000) * cost_entry["input"]
                + (total_output / 1_000_000) * cost_entry["output"]
            )

            return {
                "model": model or "all",
                "total_turns": row[0],
                "avg_latency_ms": round(row[1] or 0, 1),
                "total_input_tokens": total_input,
                "total_output_tokens": total_output,
                "safety_flags": row[4] or 0,
                "estimated_cost_usd": round(estimated_cost, 6),
            }

    def get_recent(self, n: int = 20, model: Optional[str] = None) -> List[Dict]:
        with self._conn() as conn:
            where = "WHERE model = ?" if model else ""
            params = (model,) if model else ()
            rows = conn.execute(
                f"""SELECT timestamp, model, turn, user_msg, assistant_msg,
                           latency_ms, input_tokens, output_tokens, tools_used, safety_flagged
                    FROM conversations {where}
                    ORDER BY id DESC LIMIT ?""",
                (*params, n),
            ).fetchall()
        return [
            {
                "timestamp": r[0],
                "model": r[1],
                "turn": r[2],
                "user": r[3][:80],
                "assistant": r[4][:80],
                "latency_ms": r[5],
                "input_tokens": r[6],
                "output_tokens": r[7],
                "tools": json.loads(r[8] or "[]"),
                "safety_flagged": bool(r[9]),
            }
            for r in rows
        ]
