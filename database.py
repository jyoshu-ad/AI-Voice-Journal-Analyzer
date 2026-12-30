"""SQLite database operations for AI Voice Journal Analyzer."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from config import DATABASE_PATH, UPLOADS_DIR


@contextmanager
def _get_connection(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with dictionary-style row access and close it reliably."""
    target = Path(db_path) if db_path else DATABASE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> None:
    """Create database tables if they do not already exist."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS journals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recording_date TEXT NOT NULL,
                audio_filename TEXT NOT NULL,
                original_filename TEXT DEFAULT '',
                duration_sec REAL DEFAULT 0.0,
                transcript TEXT DEFAULT '',
                audio_emotion TEXT NOT NULL,
                audio_confidence REAL NOT NULL,
                text_emotion TEXT NOT NULL,
                text_confidence REAL NOT NULL,
                confidence_score REAL NOT NULL,
                audio_scores_json TEXT DEFAULT '{}',
                text_scores_json TEXT DEFAULT '{}',
                audio_features_json TEXT DEFAULT '{}',
                analysis_mode TEXT DEFAULT '',
                notes TEXT DEFAULT ''
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT DEFAULT ''
            )
            """
        )
        conn.commit()


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite Row into a Python dictionary with parsed JSON fields."""
    item = dict(row)
    for key in ("audio_scores_json", "text_scores_json", "audio_features_json"):
        raw = item.get(key) or "{}"
        parsed_key = key.replace("_json", "")
        try:
            item[parsed_key] = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            item[parsed_key] = {}
    return item


def save_journal(
    *,
    audio_filename: str,
    transcript: str,
    audio_emotion: str,
    audio_confidence: float,
    text_emotion: str,
    text_confidence: float,
    confidence_score: float | None = None,
    recording_date: str | None = None,
    original_filename: str = "",
    duration_sec: float = 0.0,
    audio_scores: dict[str, float] | None = None,
    text_scores: dict[str, float] | None = None,
    audio_features: dict[str, Any] | None = None,
    analysis_mode: str = "",
    notes: str = "",
    db_path: Path | str | None = None,
) -> int:
    """Insert a new voice journal analysis entry and return its Journal ID."""
    init_db(db_path)

    if recording_date is None:
        recording_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if confidence_score is None:
        if transcript.strip():
            confidence_score = round((float(audio_confidence) + float(text_confidence)) / 2.0, 4)
        else:
            confidence_score = round(float(audio_confidence), 4)

    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO journals (
                recording_date,
                audio_filename,
                original_filename,
                duration_sec,
                transcript,
                audio_emotion,
                audio_confidence,
                text_emotion,
                text_confidence,
                confidence_score,
                audio_scores_json,
                text_scores_json,
                audio_features_json,
                analysis_mode,
                notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                recording_date,
                audio_filename,
                original_filename,
                float(duration_sec),
                transcript,
                audio_emotion,
                float(audio_confidence),
                text_emotion,
                float(text_confidence),
                float(confidence_score),
                json.dumps(audio_scores or {}),
                json.dumps(text_scores or {}),
                json.dumps(audio_features or {}),
                analysis_mode,
                notes,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_all_journals(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Return all saved journals ordered from newest to oldest."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM journals ORDER BY recording_date DESC, id DESC"
        ).fetchall()
    return [_row_to_dict(row) for row in rows]


def get_journal_by_id(journal_id: int, db_path: Path | str | None = None) -> dict[str, Any] | None:
    """Fetch a single journal entry by its ID."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM journals WHERE id = ?", (int(journal_id),)).fetchone()
    return _row_to_dict(row) if row else None


def get_recent_journals(limit: int = 5, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Return the most recent journal entries."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM journals ORDER BY recording_date DESC, id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [_row_to_dict(row) for row in rows]


def delete_journal(
    journal_id: int,
    delete_audio_file: bool = True,
    db_path: Path | str | None = None,
    uploads_dir: Path | str | None = None,
) -> bool:
    """Delete a journal entry and optionally remove its saved audio file."""
    init_db(db_path)
    record = get_journal_by_id(journal_id, db_path=db_path)
    if not record:
        return False

    with _get_connection(db_path) as conn:
        conn.execute("DELETE FROM journals WHERE id = ?", (int(journal_id),))
        conn.commit()

    if delete_audio_file and record.get("audio_filename"):
        folder = (Path(uploads_dir) if uploads_dir else UPLOADS_DIR).resolve()
        safe_name = Path(record["audio_filename"]).name
        audio_path = (folder / safe_name).resolve()
        if audio_path.parent == folder and audio_path.exists() and audio_path.is_file():
            try:
                audio_path.unlink()
            except OSError:
                pass
    return True


def clear_all_journals(
    delete_audio_files: bool = True,
    db_path: Path | str | None = None,
    uploads_dir: Path | str | None = None,
) -> int:
    """Delete all journal records and optionally remove uploaded audio files."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        rows = conn.execute("SELECT audio_filename FROM journals").fetchall()
        count = len(rows)
        conn.execute("DELETE FROM journals")
        conn.commit()

    if delete_audio_files:
        folder = (Path(uploads_dir) if uploads_dir else UPLOADS_DIR).resolve()
        for row in rows:
            fname = row["audio_filename"]
            if fname:
                safe_name = Path(fname).name
                audio_path = (folder / safe_name).resolve()
                if audio_path.parent == folder and audio_path.exists() and audio_path.is_file():
                    try:
                        audio_path.unlink()
                    except OSError:
                        pass
    return count


def update_journal_transcript(
    journal_id: int,
    *,
    transcript: str,
    text_emotion: str,
    text_confidence: float,
    confidence_score: float,
    text_scores: dict[str, float] | None = None,
    audio_features: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Update transcript and NLP emotion fields for an existing journal entry."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE journals
            SET transcript = ?,
                text_emotion = ?,
                text_confidence = ?,
                confidence_score = ?,
                text_scores_json = ?,
                audio_features_json = ?
            WHERE id = ?
            """,
            (
                transcript,
                text_emotion,
                float(text_confidence),
                float(confidence_score),
                json.dumps(text_scores or {}),
                json.dumps(audio_features or {}),
                int(journal_id),
            ),
        )
        conn.commit()
        return cursor.rowcount > 0


def get_journal_count(db_path: Path | str | None = None) -> int:
    """Return the total number of saved voice journals."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM journals").fetchone()
    return int(row["cnt"]) if row else 0


def set_setting(key: str, value: str, db_path: Path | str | None = None) -> None:
    """Persist a key-value setting in SQLite."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO app_settings (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )
        conn.commit()


def get_setting(key: str, default: str = "", db_path: Path | str | None = None) -> str:
    """Retrieve a saved setting from SQLite."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
    return str(row["value"]) if row else default
