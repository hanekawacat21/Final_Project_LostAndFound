"""SQLite storage for the Campus Lost & Found Matcher. Standard library only.

    python db.py          # create lostfound.db and import data/reports.csv
"""
import csv
import re
import sqlite3
from datetime import date
from pathlib import Path

from src.models import Report

BASE = Path(__file__).parent
DB_PATH = BASE / "lostfound.db"
UNKNOWN = "unknown"
DOMAINS = ("electronics", "containers", "ids", UNKNOWN)   # starter categories
PREFIX = {"lost": "L", "found": "F"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id     TEXT PRIMARY KEY,
    role   TEXT NOT NULL CHECK (role IN ('lost', 'found')),
    domain TEXT NOT NULL,
    date   TEXT NOT NULL,
    zone   TEXT NOT NULL,
    text   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS categories (name TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS zones      (name TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS resolved (
    report_id   TEXT PRIMARY KEY REFERENCES reports(id),
    resolved_on TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS matches (
    lost_id      TEXT PRIMARY KEY REFERENCES reports(id),
    found_id     TEXT NOT NULL UNIQUE REFERENCES reports(id),
    confirmed_on TEXT NOT NULL
);
"""


# ---------------------------------------------------------------- setup
def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT OR IGNORE INTO categories VALUES (?)",
                         [(d,) for d in DOMAINS])
        conn.execute("INSERT OR IGNORE INTO zones VALUES (?)", (UNKNOWN,))
        conn.execute("INSERT OR IGNORE INTO zones SELECT DISTINCT zone FROM reports")


# ------------------------------------------------- categories and zones
def _clean_name(name: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", name.strip().lower()).strip("_")


def categories() -> list:
    """All categories, 'unknown' last."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT name FROM categories ORDER BY name = 'unknown', name").fetchall()
    return [r[0] for r in rows]


def zones() -> list:
    """All campus zones, 'unknown' last."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT name FROM zones ORDER BY name = 'unknown', name").fetchall()
    return [r[0] for r in rows]


def add_category(name: str) -> str:
    name = _clean_name(name)
    if not name or len(name) > 30:
        raise ValueError("category name must be 1-30 letters, numbers or underscores")
    with connect() as conn:
        conn.execute("INSERT OR IGNORE INTO categories VALUES (?)", (name,))
    return name


def add_zone(name: str) -> str:
    name = _clean_name(name)
    if not name or len(name) > 40:
        raise ValueError("zone name must be 1-40 letters, numbers or underscores")
    with connect() as conn:
        conn.execute("INSERT OR IGNORE INTO zones VALUES (?)", (name,))
    return name


# ------------------------------------------------------------- reports
def validate(domain: str, date_str: str, zone: str, text: str, valid_domains) -> tuple:
    """Return cleaned (domain, date, zone, text) or raise ValueError."""
    domain, date_str = domain.strip().lower(), date_str.strip()
    zone, text = _clean_name(zone), text.strip()
    if domain not in valid_domains:
        raise ValueError(f"category must be one of {tuple(valid_domains)}, got {domain!r}")
    try:
        date.fromisoformat(date_str)
    except ValueError:
        raise ValueError(f"date must be YYYY-MM-DD, got {date_str!r}")
    if not zone:
        raise ValueError("zone is empty")
    if not text:
        raise ValueError("description is empty")
    return domain, date_str, zone, text


def role_of(report_id: str) -> str:
    return "lost" if report_id.startswith("L") else "found"


def next_id(conn: sqlite3.Connection, role: str) -> str:
    row = conn.execute(
        "SELECT MAX(CAST(SUBSTR(id, 2) AS INTEGER)) FROM reports WHERE role = ?", (role,)
    ).fetchone()
    return f"{PREFIX[role]}{(row[0] or 0) + 1:03d}"


def add_report(role: str, domain: str, date_str: str, zone: str, text: str) -> str:
    """Validate and insert one report with an auto-generated ID. Returns the ID."""
    domain, date_str, zone, text = validate(domain, date_str, zone, text, categories())
    with connect() as conn:
        new_id = next_id(conn, role)
        conn.execute(
            "INSERT INTO reports (id, role, domain, date, zone, text) VALUES (?,?,?,?,?,?)",
            (new_id, role, domain, date_str, zone, text))
        conn.execute("INSERT OR IGNORE INTO zones VALUES (?)", (zone,))
    return new_id


def import_csv(path) -> tuple:
    """Import rows from a reports CSV. Returns (inserted_count, [rejection messages])."""
    inserted, rejected = 0, []
    valid = categories()
    with open(path, newline="", encoding="utf-8") as f, connect() as conn:
        for line_no, row in enumerate(csv.DictReader(f), start=2):
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            rid = row.get("id", "")
            if not rid or rid[0] not in "LF":
                rejected.append(f"line {line_no}: id must start with L or F ({rid!r})")
                continue
            try:
                domain, date_str, zone, text = validate(
                    row.get("domain", ""), row.get("date", ""),
                    row.get("zone", ""), row.get("text", ""), valid)
            except ValueError as err:
                rejected.append(f"line {line_no} ({rid}): {err}")
                continue
            if conn.execute("SELECT 1 FROM reports WHERE id = ?", (rid,)).fetchone():
                rejected.append(f"line {line_no} ({rid}): duplicate id, skipped")
                continue
            conn.execute(
                "INSERT INTO reports (id, role, domain, date, zone, text) VALUES (?,?,?,?,?,?)",
                (rid, role_of(rid), domain, date_str, zone, text))
            conn.execute("INSERT OR IGNORE INTO zones VALUES (?)", (zone,))
            inserted += 1
    return inserted, rejected


def load_reports(open_only: bool = False) -> tuple:
    """Return (lost, found) as Report objects. open_only hides already-matched reports."""
    with connect() as conn:
        rows = conn.execute("SELECT * FROM reports ORDER BY id").fetchall()
    done = matched_ids() if open_only else set()
    make = lambda r: Report(id=r["id"], domain=r["domain"],
                            date=date.fromisoformat(r["date"]), zone=r["zone"], text=r["text"])
    rows = [r for r in rows if r["id"] not in done]
    return ([make(r) for r in rows if r["role"] == "lost"],
            [make(r) for r in rows if r["role"] == "found"])


# ------------------------------------------- check-offs (found / returned)
def set_resolved(report_id: str, done: bool) -> None:
    """Check a report off (lost item found, or found item returned), or undo it."""
    with connect() as conn:
        if done:
            conn.execute("INSERT OR IGNORE INTO resolved VALUES (?, ?)",
                         (report_id, date.today().isoformat()))
        else:
            conn.execute("DELETE FROM resolved WHERE report_id = ?", (report_id,))


def resolved_ids() -> set:
    with connect() as conn:
        return {r[0] for r in conn.execute("SELECT report_id FROM resolved")}


# ------------------------------------------------------------- matches
def confirm_match(lost_id: str, found_id: str) -> None:
    """Record that the admin confirmed this pair. Each report can be matched once."""
    with connect() as conn:
        roles = {r["id"]: r["role"] for r in conn.execute(
            "SELECT id, role FROM reports WHERE id IN (?, ?)", (lost_id, found_id))}
        if roles.get(lost_id) != "lost" or roles.get(found_id) != "found":
            raise ValueError("a match needs one existing lost report and one existing found report")
        try:
            conn.execute("INSERT INTO matches VALUES (?, ?, ?)",
                         (lost_id, found_id, date.today().isoformat()))
        except sqlite3.IntegrityError:
            raise ValueError("one of these reports is already matched")


def undo_match(lost_id: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM matches WHERE lost_id = ?", (lost_id,))


def matched_ids() -> set:
    with connect() as conn:
        ids = set()
        for m in conn.execute("SELECT lost_id, found_id FROM matches"):
            ids.update(m)
    return ids


def list_matches() -> list:
    with connect() as conn:
        rows = conn.execute("""
            SELECT m.lost_id, l.text AS lost_text, m.found_id, f.text AS found_text,
                   m.confirmed_on
            FROM matches m
            JOIN reports l ON l.id = m.lost_id
            JOIN reports f ON f.id = m.found_id
            ORDER BY m.confirmed_on DESC, m.lost_id""").fetchall()
    return [dict(r) for r in rows]


if __name__ == "__main__":
    init_db()
    n, bad = import_csv(BASE / "data" / "reports.csv")
    print(f"Imported {n} reports into {DB_PATH.name}")
    for msg in bad[:5]:
        print("  rejected:", msg)
    if len(bad) > 5:
        print(f"  ... and {len(bad) - 5} more")