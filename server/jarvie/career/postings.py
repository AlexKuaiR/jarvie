import re
from datetime import date, datetime
from sqlite3 import Connection

from ..config import TZ
from ..storage import dumps, loads
from .schema import connect, title_terms

KINDS = ("internship", "research")
STATUSES = (
    "interested",
    "applied",
    "oa",
    "interviewing",
    "offer",
    "rejected",
    "withdrawn",
    "expired",  # set automatically: the deadline passed and you never applied
)

# Columns a source or the research agent may set. JSON_FIELDS hold lists.
POSTING_FIELDS = {
    "url",
    "terms",
    "source",
    "ats",
    "company",
    "title",
    "kind",
    "location",
    "deadline",
    "fields",
    "paid",
    "pay",
    "grad_window",
    "prestige",
    "prestige_reason",
    "competitiveness",
    "competitiveness_reason",
    "ownership",
    "ownership_reason",
    "skills",
    "process",
    "fit_score",
    "fit_reasons",
    "raw_text",
    "resume",
    "found_by_job",
}
JSON_FIELDS = {"terms", "fields", "skills", "process"}
SCORE_FIELDS = ("prestige", "competitiveness", "ownership")


def _now() -> str:
    return datetime.now(TZ).isoformat()


def _encode(fields: dict) -> dict:
    unknown = set(fields) - POSTING_FIELDS
    if unknown:
        raise ValueError(f"unknown posting fields: {sorted(unknown)}")
    if "kind" in fields and fields["kind"] not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    for key in SCORE_FIELDS:
        value = fields.get(key)
        if value is not None and not 1 <= value <= 5:
            raise ValueError(f"{key} must be 1-5")
    if "paid" in fields and fields["paid"] is not None:
        fields["paid"] = int(bool(fields["paid"]))
    return {k: dumps(v) if k in JSON_FIELDS else v for k, v in fields.items()}


def _decode(r) -> dict:
    out = dict(r)
    for key in JSON_FIELDS:
        out[key] = loads(out[key], [])
    out["paid"] = None if out["paid"] is None else bool(out["paid"])
    return out


def save(company: str, title: str, source: str, **fields) -> int:
    """Insert a posting, or update the one with the same URL and compatible term, and return its id.

    Updating only overwrites the fields passed in, so re-scoring a posting
    doesn't erase what a source filled in earlier.
    """
    if not company or not title:
        raise ValueError("a posting needs a company and a title")
    if "terms" not in fields and (terms := title_terms(title)):
        fields["terms"] = terms
    values = _encode({"company": company, "title": title, "source": source, **fields})
    with connect() as conn:
        url = values.get("url")
        existing = _by_url(conn, url, fields.get("terms", []))
        if existing:
            sets = ", ".join(f"{k} = ?" for k in values)
            conn.execute(
                f"UPDATE postings SET {sets} WHERE id = ?", (*values.values(), existing["id"])
            )
            return existing["id"]
        values["found_at"] = _now()
        cols = ", ".join(values)
        marks = ", ".join("?" for _ in values)
        cur = conn.execute(
            f"INSERT INTO postings ({cols}) VALUES ({marks})", tuple(values.values())
        )
        return cur.lastrowid


_COMPANY_ENDINGS = re.compile(r"\b(inc|incorporated|llc|ltd|limited|corp|corporation|co|company)\b")


def _squash(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def role_key(company: str, title: str) -> tuple[str, str]:
    """What makes two listings the same job, ignoring case, punctuation and "Inc."."""
    return _squash(_COMPANY_ENDINGS.sub(" ", company.lower())), _squash(title)


def same_place(a: str | None, b: str | None) -> bool:
    """False only when both give a location and neither contains the other."""
    a, b = _squash(a), _squash(b)
    return not a or not b or a in b or b in a


def compatible(a: list[str], b: list[str]) -> bool:
    """Unknown terms keep legacy matching. Explicit cycles must overlap."""
    return not a or not b or not set(map(str.casefold, a)).isdisjoint(map(str.casefold, b))


def _by_url(conn: Connection, url: str | None, terms: list[str]):
    if url:
        for row in conn.execute(
            """SELECT id, url, terms, found_by_job, fit_score, raw_text IS NOT NULL AS has_text
               FROM postings WHERE url = ? ORDER BY id DESC""",
            (url,),
        ):
            if compatible(terms, loads(row["terms"], [])):
                return row
    return None


def find_same_role(
    company: str, title: str, location: str | None, url: str | None, terms: list[str]
) -> dict | None:
    """Prefer the exact URL, then a compatible listing on another board."""
    key = role_key(company, title)
    with connect() as conn:
        exact = _by_url(conn, url, terms)
        if exact:
            return dict(exact)
        for r in conn.execute(
            """SELECT id, company, title, location, terms, fit_score, found_by_job, url,
                      raw_text IS NOT NULL AS has_text FROM postings"""
        ):
            if (
                role_key(r["company"], r["title"]) == key
                and same_place(r["location"], location)
                and compatible(terms, loads(r["terms"], []))
            ):
                return dict(r)
    return None


def scored_listings(except_job: int | None):
    """Exclude this job's own scores when resuming an interrupted search."""
    with connect() as conn:
        return conn.execute(
            """SELECT id, company, title, location, url, terms FROM postings
               WHERE fit_score IS NOT NULL
                 AND (? IS NULL OR found_by_job IS NULL OR found_by_job != ?)""",
            (except_job, except_job),
        ).fetchall()


def update(posting_id: int, **fields) -> bool:
    """Change fields of a saved posting by id (works for postings without a URL)."""
    if not fields:
        return False
    values = _encode(fields)
    sets = ", ".join(f"{k} = ?" for k in values)
    with connect() as conn:
        cur = conn.execute(
            f"UPDATE postings SET {sets} WHERE id = ?", (*values.values(), posting_id)
        )
        return cur.rowcount > 0


def set_resume(posting_id: int, name: str | None, only_if_unset: bool = False) -> bool:
    """Pick the resume a posting uses (None = back to best match by fields).

    only_if_unset is for the research agent's suggestion, so it never overrides yours.
    """
    sql = "UPDATE postings SET resume = ? WHERE id = ?"
    if only_if_unset:
        sql += " AND resume IS NULL"
    with connect() as conn:
        return conn.execute(sql, (name, posting_id)).rowcount > 0


def get(posting_id: int) -> dict | None:
    with connect() as conn:
        r = conn.execute(
            """SELECT postings.*, applications.status, applications.has_coffee_chat
               FROM postings LEFT JOIN applications ON applications.posting_id = postings.id
               WHERE postings.id = ?""",
            (posting_id,),
        ).fetchone()
    if r is None:
        return None
    out = _decode(r)
    out["has_coffee_chat"] = bool(out["has_coffee_chat"])
    return out


SORTS = {
    "fit": "fit_score IS NULL, fit_score DESC",
    "deadline": "deadline IS NULL, deadline",
    "newest": "found_at DESC, postings.id DESC",
}


def search(
    kind: str | None = None,
    field: str | None = None,
    status: str | None = None,
    min_fit: float | None = None,
    sort: str = "fit",
    limit: int = 50,
    query: str | None = None,
    include_expired: bool = False,
) -> list[dict]:
    """Postings matching every filter given. status "none" means not acted on yet.

    Expired postings (deadline passed, never applied) are left out unless you ask for
    status "expired", pass include_expired, or name the posting with a query.

    query is how you'd say it ("the NVIDIA Ignite SWE internship"): matched word by word
    against company and title, ignoring case, filler words and abbreviations (SWE =
    software engineering). The postings matching the most words come back, so one
    misheard word ("Suite" for "SWE") doesn't hide the right one.
    """
    if sort not in SORTS:
        raise ValueError(f"sort must be one of {sorted(SORTS)}")
    expire_past_due()  # one quick query, so every list is up to date without a scheduler
    sql = """SELECT postings.*, applications.status, applications.has_coffee_chat
             FROM postings LEFT JOIN applications ON applications.posting_id = postings.id
             WHERE 1 = 1"""
    args: list = []
    if kind:
        sql += " AND kind = ?"
        args.append(kind)
    if field:
        # fields is a JSON list; json_each lets SQLite look inside it.
        sql += " AND EXISTS (SELECT 1 FROM json_each(postings.fields) WHERE value = ?)"
        args.append(field)
    if status == "none":
        sql += " AND applications.status IS NULL"
    elif status:
        sql += " AND applications.status = ?"
        args.append(status)
    if status != "expired" and not include_expired and not query_words(query or ""):
        sql += " AND applications.status IS NOT 'expired'"
    if min_fit is not None:
        sql += " AND fit_score >= ?"
        args.append(min_fit)
    sql += f" ORDER BY {SORTS[sort]}"
    words = query_words(query or "")
    if not words:
        sql += " LIMIT ?"
        args.append(limit)
    with connect() as conn:
        rows = conn.execute(sql, args).fetchall()
    out = []
    for r in rows:
        item = _decode(r)
        item["has_coffee_chat"] = bool(item["has_coffee_chat"])
        out.append(item)
    if words:
        # Keep the postings that match the most query words, in the chosen sort order.
        scored = [(match_count(p, words), p) for p in out]
        best = max((n for n, _ in scored), default=0)
        out = [p for n, p in scored if n == best and n > 0][:limit]
    return out


# Spoken words that say nothing about which posting it is.
FILLER = set(
    "the a an at for of in on to my that this one job jobs role position program "
    "intern interns internship internships summer fall spring winter 2026 2027 2028".split()
)
# Abbreviations people say -> words that appear in titles.
ABBREVIATIONS = {
    "swe": ["swe", "software"],
    "sde": ["sde", "software"],
    "sw": ["software"],
    "mle": ["mle", "machine learning"],
    "ml": ["ml", "machine learning"],
    "ai": ["ai", "artificial intelligence"],
    "qr": ["quant", "quantitative"],
    "qt": ["quant", "quantitative"],
    "pm": ["pm", "product"],
    "ds": ["data science"],
}


def query_words(query: str) -> list[list[str]]:
    """Each meaningful word of a query, as the alternatives that count as a match."""
    words = re.findall(r"[a-z0-9+#&]+", query.lower())
    return [ABBREVIATIONS.get(w, [w]) for w in words if w not in FILLER]


def match_count(posting: dict, words: list[list[str]]) -> int:
    text = f"{posting['company']} {posting['title']}".lower()
    # \b at the start only, so "engineer" matches "engineering".
    return sum(
        any(re.search(rf"\b{re.escape(alt)}", text) for alt in alternatives)
        for alternatives in words
    )


def set_status(posting_id: int, status: str, note: str | None = None) -> int:
    """Record where an application stands, creating it on first use. Returns its id."""
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute("SELECT 1 FROM postings WHERE id = ?", (posting_id,)).fetchone() is None:
            raise ValueError(f"no posting {posting_id}")
        return _write_status(conn, posting_id, status, note)


def _write_status(conn: Connection, posting_id: int, status: str, note: str | None) -> int:
    now = _now()
    app = conn.execute("SELECT id FROM applications WHERE posting_id = ?", (posting_id,)).fetchone()
    if app is None:
        app_id = conn.execute(
            """INSERT INTO applications (posting_id, status, notes, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?) RETURNING id""",
            (posting_id, status, note, now, now),
        ).fetchone()[0]
    else:
        app_id = app["id"]
        conn.execute(
            "UPDATE applications SET status = ?, updated_at = ? WHERE id = ?",
            (status, now, app_id),
        )
    conn.execute(
        "INSERT INTO status_events (application_id, status, note, at) VALUES (?, ?, ?, ?)",
        (app_id, status, note, now),
    )
    return app_id


def set_coffee_chat(posting_id: int, had_chat: bool = True) -> bool:
    """Mark whether there's been a coffee chat for this posting's company or team."""
    with connect() as conn:
        cur = conn.execute(
            "UPDATE applications SET has_coffee_chat = ?, updated_at = ? WHERE posting_id = ?",
            (int(had_chat), _now(), posting_id),
        )
        return cur.rowcount > 0


def history(posting_id: int) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            """SELECT status_events.status, status_events.note, status_events.at
               FROM status_events JOIN applications ON applications.id = application_id
               WHERE applications.posting_id = ? ORDER BY status_events.id""",
            (posting_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def pipeline_summary() -> dict:
    """How many applications are at each status, plus how many have had a coffee chat."""
    with connect() as conn:
        counts = {
            r["status"]: r["n"]
            for r in conn.execute(
                "SELECT status, COUNT(*) AS n FROM applications GROUP BY status"
            ).fetchall()
        }
        chats = conn.execute(
            "SELECT COUNT(*) FROM applications WHERE has_coffee_chat = 1"
        ).fetchone()[0]
    return {"by_status": {s: counts.get(s, 0) for s in STATUSES}, "coffee_chats": chats}


def days_left(posting: dict, today: date | None = None) -> int | None:
    """Days until the deadline (0 = today, negative = passed), or None if unknown."""
    if not posting.get("deadline"):
        return None
    try:
        due = date.fromisoformat(posting["deadline"])
    except ValueError:
        return None
    return (due - (today or date.today())).days


def reminder_deadlines(start: date, end: date) -> list[dict]:
    """Dated postings the user is interested in, without changing application status."""
    with connect() as conn:
        rows = conn.execute(
            """SELECT postings.id, title, company, deadline FROM postings
               JOIN applications ON applications.posting_id = postings.id
               WHERE applications.status = 'interested' AND deadline BETWEEN ? AND ?
               ORDER BY deadline, postings.id""",
            (start.isoformat(), end.isoformat()),
        ).fetchall()
    return [dict(row) for row in rows]


def expire_past_due(today: date | None = None) -> list[int]:
    """Mark postings expired when the deadline passed and you never got past interested.

    Postings with no known deadline are never expired. It's reversible: setting
    "applied" (or later) by hand brings a posting back, and so does fixing a wrong
    deadline and setting it back to "interested".
    """
    today_text = (today or date.today()).isoformat()
    with connect() as conn:
        # Hold the write lock from eligibility check through recording the status and history.
        conn.execute("BEGIN IMMEDIATE")
        rows = conn.execute(
            """SELECT postings.id, postings.deadline
               FROM postings LEFT JOIN applications ON applications.posting_id = postings.id
               WHERE postings.deadline IS NOT NULL AND postings.deadline < ?
                 AND (applications.status IS NULL OR applications.status = 'interested')""",
            (today_text,),
        ).fetchall()
        for r in rows:
            _write_status(
                conn, r["id"], "expired", f"deadline {r['deadline']} passed; never applied"
            )
    return [r["id"] for r in rows]


def fill_deadlines(today: date | None = None) -> list[int]:
    """Find deadlines stated in saved descriptions for postings that have none yet."""
    from .filters import find_deadline

    with connect() as conn:
        rows = conn.execute(
            "SELECT id, raw_text FROM postings WHERE deadline IS NULL AND raw_text IS NOT NULL"
        ).fetchall()
    found = []
    for r in rows:
        if deadline := find_deadline(r["raw_text"], today):
            update(r["id"], deadline=deadline)
            found.append(r["id"])
    return found
