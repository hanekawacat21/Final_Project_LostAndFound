"""SQLite storage for the Campus Lost & Found Matcher. Standard library only.

    python db.py          # create lostfound.db and import data/reports.csv
"""
import csv
import re
import sqlite3
from datetime import date
from pathlib import Path

from src.models import Report

# the database file lives right next to this script
BASE = Path(__file__).parent
DB_PATH = BASE / "lostfound.db"
# "unknown" is the i-don't-know choice for both item types and places
UNKNOWN = "unknown"
DOMAINS = ("electronics", "containers", "ids", UNKNOWN)   # starter categories
# ids start with L for lost and F for found, like L001 or F014
PREFIX = {"lost": "L", "found": "F"}

# one big table for every lost and found report, then small tables for the dropdown lists,
# the ticked-off items, and the old confirm-a-pair idea (matches, the app doesn't use it now)
# "if not exists" means running this again won't wipe anything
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
    # this lets me read columns by name, like row["id"], instead of by position
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)
        # put in the starter types and the "unknown" place, "or ignore" skips ones that already exist
        conn.executemany("INSERT OR IGNORE INTO categories VALUES (?)",
                         [(d,) for d in DOMAINS])
        conn.execute("INSERT OR IGNORE INTO zones VALUES (?)", (UNKNOWN,))
        # any place already used by a report becomes a dropdown choice too
        conn.execute("INSERT OR IGNORE INTO zones SELECT DISTINCT zone FROM reports")


# ------------------------------------------------- categories and zones
def _clean_name(name: str) -> str:
    # lowercase it, turn anything that isn't a letter or number into _, then trim stray underscores
    # so "Chapel Garden!" ends up as chapel_garden
    return re.sub(r"[^a-z0-9_]+", "_", name.strip().lower()).strip("_")


def categories() -> list:
    """All categories, 'unknown' last."""
    with connect() as conn:
        # ordering by (name = 'unknown') puts false (0) first, so "unknown" sinks to the bottom
        rows = conn.execute(
            "SELECT name FROM categories ORDER BY name = 'unknown', name").fetchall()
    return [r[0] for r in rows]


def zones() -> list:
    """All campus zones, 'unknown' last."""
    with connect() as conn:
        # same trick as above to keep "unknown" at the bottom
        rows = conn.execute(
            "SELECT name FROM zones ORDER BY name = 'unknown', name").fetchall()
    return [r[0] for r in rows]


def add_category(name: str) -> str:
    name = _clean_name(name)
    # empty or super long names are rejected
    if not name or len(name) > 30:
        raise ValueError("category name must be 1-30 letters, numbers or underscores")
    with connect() as conn:
        # "or ignore" means adding the same one twice does no harm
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
    # tidy everything up first so " Library " and "library" count as the same thing
    domain, date_str = domain.strip().lower(), date_str.strip()
    zone, text = _clean_name(zone), text.strip()
    if domain not in valid_domains:
        raise ValueError(f"category must be one of {tuple(valid_domains)}, got {domain!r}")
    # fromisoformat is the date check: it blows up on anything that isn't YYYY-MM-DD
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
    # the first letter tells us which kind it is
    return "lost" if report_id.startswith("L") else "found"


def next_id(conn: sqlite3.Connection, role: str) -> str:
    # find the biggest number used so far for this kind (SUBSTR drops the L or F), then add 1
    # the :03d pads it to three digits, so 5 becomes 005. if there are none yet it starts at 001
    row = conn.execute(
        "SELECT MAX(CAST(SUBSTR(id, 2) AS INTEGER)) FROM reports WHERE role = ?", (role,)
    ).fetchone()
    return f"{PREFIX[role]}{(row[0] or 0) + 1:03d}"


def add_report(role: str, domain: str, date_str: str, zone: str, text: str) -> str:
    """Validate and insert one report with an auto-generated ID. Returns the ID."""
    # check and clean first, so nothing bad ever reaches the database
    domain, date_str, zone, text = validate(domain, date_str, zone, text, categories())
    with connect() as conn:
        new_id = next_id(conn, role)
        conn.execute(
            "INSERT INTO reports (id, role, domain, date, zone, text) VALUES (?,?,?,?,?,?)",
            (new_id, role, domain, date_str, zone, text))
        # if this is a brand new place, add it to the dropdown too
        conn.execute("INSERT OR IGNORE INTO zones VALUES (?)", (zone,))
    return new_id


def import_csv(path) -> tuple:
    """Import rows from a reports CSV. Returns (inserted_count, [rejection messages])."""
    inserted, rejected = 0, []
    valid = categories()
    # one connection for the whole file, so it's fast and saves everything together at the end
    with open(path, newline="", encoding="utf-8") as f, connect() as conn:
        # start=2 because line 1 is the header, so the numbers match what you'd see in the file
        for line_no, row in enumerate(csv.DictReader(f), start=2):
            # trim spaces off the headers and cells, and turn blanks (None) into empty strings
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            rid = row.get("id", "")
            if not rid or rid[0] not in "LF":
                rejected.append(f"line {line_no}: id must start with L or F ({rid!r})")
                continue
            # same checks as add_report, but a bad row gets skipped and noted instead of stopping everything
            try:
                domain, date_str, zone, text = validate(
                    row.get("domain", ""), row.get("date", ""),
                    row.get("zone", ""), row.get("text", ""), valid)
            except ValueError as err:
                rejected.append(f"line {line_no} ({rid}): {err}")
                continue
            # skip ids that are already in there, which is why running db.py twice is safe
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
    # open_only is left over from the confirm-a-pair idea, the app never turns it on now
    done = matched_ids() if open_only else set()
    # turns a database row back into a Report object, including turning the date text into a real date
    make = lambda r: Report(id=r["id"], domain=r["domain"],
                            date=date.fromisoformat(r["date"]), zone=r["zone"], text=r["text"])
    rows = [r for r in rows if r["id"] not in done]
    # split them into lost and found
    return ([make(r) for r in rows if r["role"] == "lost"],
            [make(r) for r in rows if r["role"] == "found"])


# ------------------------------------------- check-offs (found / returned)
def set_resolved(report_id: str, done: bool) -> None:
    """Check a report off (lost item found, or found item returned), or undo it."""
    with connect() as conn:
        # ticked: save it with today's date (once, ticking twice does nothing). unticked: remove it
        if done:
            conn.execute("INSERT OR IGNORE INTO resolved VALUES (?, ?)",
                         (report_id, date.today().isoformat()))
        else:
            conn.execute("DELETE FROM resolved WHERE report_id = ?", (report_id,))


def resolved_ids() -> set:
    # just the ids of everything that's been ticked off
    with connect() as conn:
        return {r[0] for r in conn.execute("SELECT report_id FROM resolved")}


# ------------------------------------------------------------- matches
# everything below is from the earlier confirm-a-pair idea and the app doesn't call it anymore
# to delete it you'd also remove the matches table above and the open_only bit in load_reports
def confirm_match(lost_id: str, found_id: str) -> None:
    """Record that the admin confirmed this pair. Each report can be matched once."""
    with connect() as conn:
        # look up both ids to make sure one is really lost and the other really found
        roles = {r["id"]: r["role"] for r in conn.execute(
            "SELECT id, role FROM reports WHERE id IN (?, ?)", (lost_id, found_id))}
        if roles.get(lost_id) != "lost" or roles.get(found_id) != "found":
            raise ValueError("a match needs one existing lost report and one existing found report")
        # the table's primary key and UNIQUE rule throw an error if either one is already matched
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
        # each row is a (lost_id, found_id) pair, so update() adds both ids to the set
        for m in conn.execute("SELECT lost_id, found_id FROM matches"):
            ids.update(m)
    return ids


def list_matches() -> list:
    with connect() as conn:
        # join the matches table to reports twice, once to get the lost text and once for the found text
        rows = conn.execute("""
            SELECT m.lost_id, l.text AS lost_text, m.found_id, f.text AS found_text,
                   m.confirmed_on
            FROM matches m
            JOIN reports l ON l.id = m.lost_id
            JOIN reports f ON f.id = m.found_id
            ORDER BY m.confirmed_on DESC, m.lost_id""").fetchall()
    return [dict(r) for r in rows]


# only runs when you type "python db.py", not when app.py imports this file
if __name__ == "__main__":
    init_db()
    n, bad = import_csv(BASE / "data" / "reports.csv")
    print(f"Imported {n} reports into {DB_PATH.name}")
    # show the first few problems, not a wall of them
    for msg in bad[:5]:
        print("  rejected:", msg)
    if len(bad) > 5:
        print(f"  ... and {len(bad) - 5} more")