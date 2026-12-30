import re

from ..storage import connect_with, dumps

# Postings and application tracking. People and emails live in jarvie/outreach, which
# works on its own; an email may point at a posting here, but doesn't have to.
# List-valued columns (terms, fields, skills, process) are stored as JSON text.
POSTINGS_SCHEMA = """
CREATE TABLE IF NOT EXISTS postings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT,
    terms TEXT,
    source TEXT NOT NULL,           -- 'greenhouse', 'lever', 'ashby', 'simplify', 'handshake', 'web'
    ats TEXT,                       -- how you apply: 'greenhouse', 'workday', 'handshake', ...
    company TEXT NOT NULL,          -- company or lab
    title TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'internship',   -- 'internship' or 'research'
    location TEXT,
    deadline TEXT,                  -- 'YYYY-MM-DD'
    fields TEXT,                    -- JSON list, e.g. ["machine learning"]
    paid INTEGER,                   -- 1, 0, or NULL when unknown
    pay TEXT,
    grad_window TEXT,               -- graduation dates the posting accepts, as written
    prestige INTEGER, prestige_reason TEXT,               -- 1-5 rubric scores
    competitiveness INTEGER, competitiveness_reason TEXT,
    ownership INTEGER, ownership_reason TEXT,
    skills TEXT,                    -- JSON list
    process TEXT,                   -- JSON list of steps, e.g. ["oa", "essays"]
    fit_score REAL, fit_reasons TEXT,
    raw_text TEXT,
    resume TEXT,                    -- resume name picked for it; NULL = best match by fields
    found_at TEXT NOT NULL,
    found_by_job INTEGER
);
"""
CAREER_SCHEMA = (
    POSTINGS_SCHEMA
    + """
CREATE TABLE IF NOT EXISTS applications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    posting_id INTEGER NOT NULL UNIQUE REFERENCES postings(id),
    status TEXT NOT NULL,
    has_coffee_chat INTEGER NOT NULL DEFAULT 0,
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    posting_id INTEGER NOT NULL REFERENCES postings(id),
    kind TEXT NOT NULL,             -- 'cover_letter' or 'essay'
    question TEXT,                  -- the essay prompt (essays only)
    version INTEGER NOT NULL,       -- 1, 2, ... per posting + kind + question
    text TEXT NOT NULL,
    flagged TEXT,                   -- JSON list: claims not found in your resume
    research_notes TEXT,            -- what the writer learned about the company
    created_at TEXT NOT NULL,
    found_by_job INTEGER
);
CREATE TABLE IF NOT EXISTS status_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id INTEGER NOT NULL REFERENCES applications(id),
    status TEXT NOT NULL,
    note TEXT,
    at TEXT NOT NULL
);
"""
)


# Columns added after the first release. CREATE TABLE IF NOT EXISTS doesn't change a
# table that already exists, so a database made before them gets them added here.
ADDED_COLUMNS = {"postings": {"resume": "TEXT"}}


def title_terms(title: str) -> list[str]:
    return re.findall(r"\b(?:spring|summer|fall|autumn|winter) 20\d{2}\b", title, re.I)


def connect():
    conn = connect_with(CAREER_SCHEMA)
    for table, cols in ADDED_COLUMNS.items():
        have = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        for col, sql_type in cols.items():
            if col not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {sql_type}")
    # Older databases enforced URL uniqueness across recruiting cycles.
    if "terms" not in {r[1] for r in conn.execute("PRAGMA table_info(postings)")}:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            columns = [r[1] for r in conn.execute("PRAGMA table_info(postings)")]
            if "terms" not in columns:
                names = ", ".join(columns)
                conn.execute(POSTINGS_SCHEMA.replace("postings (", "postings_new ("))
                conn.execute(f"INSERT INTO postings_new ({names}) SELECT {names} FROM postings")
                for row in conn.execute("SELECT id, title FROM postings"):
                    if terms := title_terms(row["title"]):
                        conn.execute(
                            "UPDATE postings_new SET terms = ? WHERE id = ?",
                            (dumps(terms), row["id"]),
                        )
                conn.execute("DROP TABLE postings")
                conn.execute("ALTER TABLE postings_new RENAME TO postings")
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS posting_cycle ON postings(url, COALESCE(terms, '[]'))"
    )
    return conn
