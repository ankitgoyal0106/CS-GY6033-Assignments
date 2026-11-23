"""Local history of completed ask commands and their citations."""

from contextlib import closing
from pathlib import Path
import sqlite3


def _path(root: Path) -> Path:
    bundle = root.resolve()
    return bundle.with_name(f"{bundle.name}-history.sqlite3")


def record(root: Path, question: str, answer: str, analysis_iri: str | None) -> None:
    """Save the answer and citation text as rendered when the question ran."""
    with closing(sqlite3.connect(_path(root))) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS questions (
                id INTEGER PRIMARY KEY,
                asked_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                analysis_iri TEXT
            )
        """)
        db.execute(
            "INSERT INTO questions (question, answer, analysis_iri) VALUES (?, ?, ?)",
            (question, answer, analysis_iri),
        )


def format_history(root: Path) -> str:
    path = _path(root)
    empty = "No questions in history yet."
    if not path.is_file():
        return empty

    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""
            SELECT asked_at, question, answer, analysis_iri
            FROM questions
            ORDER BY id DESC
        """).fetchall()

    entries = []
    for asked_at, question, answer, analysis_iri in rows:
        lines = [f"{asked_at}  {question}", answer]
        if analysis_iri:
            lines.append(f"Saved analysis: {analysis_iri}")
        entries.append("\n".join(lines))
    return "\n\n".join(entries) or empty
