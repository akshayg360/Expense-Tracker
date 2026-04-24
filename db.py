import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

DB_PATH = Path(__file__).parent / "expenses.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS statements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    file_hash TEXT UNIQUE NOT NULL,
    bank_name TEXT NOT NULL,
    account_holder TEXT NOT NULL,
    account_type TEXT NOT NULL,
    period_start DATE,
    period_end DATE,
    uploaded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    statement_id INTEGER NOT NULL REFERENCES statements(id) ON DELETE CASCADE,
    date DATE NOT NULL,
    description TEXT NOT NULL,
    amount REAL NOT NULL,
    type TEXT NOT NULL CHECK (type IN ('debit', 'credit')),
    category TEXT NOT NULL,
    is_bill INTEGER NOT NULL DEFAULT 0,
    is_investment INTEGER NOT NULL DEFAULT 0,
    bank_name TEXT NOT NULL,
    account_label TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tx_date ON transactions(date);
CREATE INDEX IF NOT EXISTS idx_tx_category ON transactions(category);
CREATE INDEX IF NOT EXISTS idx_tx_bank ON transactions(bank_name);
"""


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)


def statement_exists(file_hash: str) -> bool:
    with connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM statements WHERE file_hash = ?", (file_hash,)
        ).fetchone()
        return row is not None


def find_overlapping_statements(
    bank_name: str, account_holder: str, period_start: str, period_end: str
) -> list[sqlite3.Row]:
    """Return statements for the same (bank, account holder) whose date range overlaps."""
    with connect() as conn:
        return conn.execute(
            """SELECT * FROM statements
               WHERE bank_name = ? AND account_holder = ?
                 AND NOT (period_end < ? OR period_start > ?)
               ORDER BY period_start""",
            (bank_name, account_holder, period_start, period_end),
        ).fetchall()


def _existing_transaction_keys(
    bank_name: str, account_label: str, period_start: str, period_end: str
) -> set[tuple]:
    """Fingerprints for existing transactions in the given account + date window.

    Description is lowercased + stripped so small narration differences don't
    cause dedup to miss a genuine duplicate."""
    with connect() as conn:
        rows = conn.execute(
            """SELECT date, amount, type, description FROM transactions
               WHERE bank_name = ? AND account_label = ?
                 AND date BETWEEN ? AND ?""",
            (bank_name, account_label, period_start, period_end),
        ).fetchall()
    return {
        (r["date"], round(float(r["amount"]), 2), r["type"], r["description"].strip().lower())
        for r in rows
    }


def save_statement(
    parsed: dict[str, Any], filename: str, file_hash: str
) -> tuple[int, int, int]:
    """Insert the statement and its non-duplicate transactions.

    Returns (statement_id, inserted_count, skipped_count)."""
    bank_name = parsed["bank_name"]
    account_label = f"{parsed['account_holder']} · {parsed['account_type']}"
    period_start = parsed["period_start"]
    period_end = parsed["period_end"]

    existing_keys = _existing_transaction_keys(
        bank_name, account_label, period_start, period_end
    )

    fresh: list[dict] = []
    skipped = 0
    for t in parsed["transactions"]:
        key = (
            t["date"],
            round(float(t["amount"]), 2),
            t["type"],
            t["description"].strip().lower(),
        )
        if key in existing_keys:
            skipped += 1
            continue
        # Guard against duplicates WITHIN the same new statement too.
        existing_keys.add(key)
        fresh.append(t)

    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO statements
            (filename, file_hash, bank_name, account_holder, account_type,
             period_start, period_end, uploaded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                filename,
                file_hash,
                bank_name,
                parsed["account_holder"],
                parsed["account_type"],
                period_start,
                period_end,
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        stmt_id = cur.lastrowid
        if fresh:
            rows = [
                (
                    stmt_id,
                    t["date"],
                    t["description"],
                    t["amount"],
                    t["type"],
                    t["category"],
                    int(t["is_bill"]),
                    int(t["is_investment"]),
                    bank_name,
                    account_label,
                )
                for t in fresh
            ]
            conn.executemany(
                """INSERT INTO transactions
                (statement_id, date, description, amount, type, category,
                 is_bill, is_investment, bank_name, account_label)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )
        return stmt_id, len(fresh), skipped


def list_statements() -> list[sqlite3.Row]:
    with connect() as conn:
        return conn.execute(
            "SELECT * FROM statements ORDER BY period_start DESC, uploaded_at DESC"
        ).fetchall()


def delete_statement(stmt_id: int) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM statements WHERE id = ?", (stmt_id,))
