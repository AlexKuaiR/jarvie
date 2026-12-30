"""Email drafts, approval, and delivery state."""

import sqlite3
from datetime import datetime, time, timedelta

from ..config import TZ
from ..storage import dumps, loads
from . import contacts
from .schema import connect

PURPOSES = ("coffee_chat", "research_inquiry", "referral", "advice", "other")
WINDOW_START, WINDOW_END = time(9, 0), time(17, 0)
MIN_DELIVERY_GAP = timedelta(minutes=20)

# The status changes set_status allows; it refuses anything else, so e.g. a draft can't be
# marked sent without being approved first. Delivery (claim_delivery, finish_delivery,
# resolve_delivery) and contact changes (contacts.set_email, contacts.mark_do_not_contact)
# update status with their own SQL, outside this table.
TRANSITIONS = {
    "drafted": {"approved", "stopped"},
    "approved": {"scheduled", "drafted", "stopped"},
    "scheduled": {"sent", "approved", "stopped"},
    "sending": set(),
    "delivery_review": set(),
    "sent": {"replied", "bounced", "stopped"},
    "replied": set(),
    "bounced": set(),
    "stopped": set(),
}
# One email per person may be in these; the unique index in schema.py enforces it.
ACTIVE = ("drafted", "approved", "scheduled", "sending", "delivery_review", "sent")


class OutreachRefused(Exception):
    """A draft or status change that would break an outreach rule."""


def _now() -> str:
    return datetime.now(TZ).isoformat()


def add_draft(
    contact_id: int,
    subject: str,
    body: str,
    purpose: str = "coffee_chat",
    posting_id: int | None = None,
    summary: dict | None = None,
    resume: str | None = None,
) -> int:
    """Store a draft email to one person. posting_id optionally ties it to a career posting.

    summary is the plan the writer wrote it from; resume is the resume choice used, so a
    rewrite later draws on the same one.
    """
    if purpose not in PURPOSES:
        raise ValueError(f"purpose must be one of {PURPOSES}")
    contact = contacts.get(contact_id)
    if contact is None:
        raise OutreachRefused(f"no contact {contact_id}")
    if contact["do_not_contact"]:
        raise OutreachRefused(f"{contact['name']} is marked do-not-contact")
    if not contact["email"]:
        raise OutreachRefused(f"no email address for {contact['name']}")
    if not subject.strip() or not body.strip():
        raise OutreachRefused("a draft needs a subject and a body")
    now = _now()
    try:
        with connect() as conn:
            outreach_id = conn.execute(
                """INSERT INTO outreach
                   (contact_id, purpose, posting_id, subject, body, status, summary, resume,
                    created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, 'drafted', ?, ?, ?, ?)""",
                (
                    contact_id,
                    purpose,
                    posting_id,
                    subject.strip(),
                    body.strip(),
                    dumps(summary),
                    resume,
                    now,
                    now,
                ),
            ).lastrowid
            _record(conn, outreach_id, "jarvie")
    except sqlite3.IntegrityError as e:
        # The partial unique index: this person already has a live thread.
        raise OutreachRefused(f"{contact['name']} already has an email in progress") from e
    return outreach_id


def _decode(r) -> dict:
    out = dict(r)
    out["summary"] = loads(out.get("summary"))
    return out


def _record(
    conn: sqlite3.Connection, outreach_id: int, by: str, instruction: str | None = None
) -> None:
    """Save the draft as it is now as a version, so any version can be restored."""
    conn.execute(
        """INSERT INTO outreach_revisions
           (outreach_id, subject, body, summary, by, instruction, created_at)
           SELECT id, subject, body, summary, ?, ?, ? FROM outreach WHERE id = ?""",
        (by, instruction, _now(), outreach_id),
    )


def _editable(outreach_id: int) -> dict:
    current = get(outreach_id)
    if current is None or current["status"] != "drafted":
        raise OutreachRefused("only drafts can be edited")
    return current


def get(outreach_id: int) -> dict | None:
    with connect() as conn:
        r = conn.execute("SELECT * FROM outreach WHERE id = ?", (outreach_id,)).fetchone()
    return _decode(r) if r else None


def _change_status(
    outreach_id: int,
    previous: str,
    status: str,
    fields: dict,
    require_contact: bool = False,
    expected_email: str | None = None,
) -> bool:
    values = {"status": status, "updated_at": _now(), **fields}
    sets = ", ".join(f"{key} = ?" for key in values)
    sql = f"UPDATE outreach SET {sets} WHERE id = ? AND status = ?"
    args = [*values.values(), outreach_id, previous]
    if require_contact:
        sql += """ AND EXISTS (SELECT 1 FROM contacts
                              WHERE id = outreach.contact_id AND do_not_contact = 0"""
        if expected_email is not None:
            sql += " AND email = ?"
            args.append(expected_email)
        sql += ")"
    with connect() as conn:
        return conn.execute(sql, args).rowcount > 0


def set_status(
    outreach_id: int, status: str, *, reviewed_email: str | None = None, **fields
) -> None:
    """Move an email along its path. fields may set scheduled_at, sent_at,
    gmail_message_id or gmail_thread_id."""
    allowed_fields = {"scheduled_at", "sent_at", "gmail_message_id", "gmail_thread_id"}
    if set(fields) - allowed_fields:
        raise ValueError(f"unknown outreach fields: {sorted(set(fields) - allowed_fields)}")
    current = get(outreach_id)
    if current is None:
        raise OutreachRefused(f"no outreach {outreach_id}")
    if status not in TRANSITIONS[current["status"]]:
        raise OutreachRefused(f"can't go from {current['status']} to {status}")
    require_contact = status in ("approved", "scheduled", "sent")
    expected_email = None
    if require_contact:
        contact = contacts.get(current["contact_id"])
        if contact is None:
            raise OutreachRefused("the contact no longer exists")
        if contact["do_not_contact"]:
            raise OutreachRefused(f"{contact['name']} is marked do-not-contact")
        if status == "approved":
            expected_email = contact["email"] if reviewed_email is None else reviewed_email
            fields["approved_email"] = expected_email
        elif status == "scheduled":
            expected_email = current["approved_email"]
        if status in ("approved", "scheduled") and (
            not expected_email or contact["email"] != expected_email
        ):
            raise OutreachRefused(
                "the recipient address changed or is missing. Review the draft again"
            )
    if status == "drafted":
        fields.update(approved_email=None, scheduled_at=None)
    if not _change_status(
        outreach_id, current["status"], status, fields, require_contact, expected_email
    ):
        raise OutreachRefused(
            "the email status or recipient address changed. Review the draft again"
        )


def claim_delivery(
    outreach_id: int, scheduled_at: str, cap: int, now: datetime | None = None
) -> dict | None:
    """Atomically reserve both the approved message and its delivery allowance."""
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        now = (now or datetime.now(TZ)).astimezone(TZ)
        if not within_delivery_window(now) or datetime.fromisoformat(scheduled_at) > now:
            return None
        start = datetime.combine(now.date(), time.min, TZ)
        end = start + timedelta(days=1)
        count, last = conn.execute(
            """SELECT COUNT(CASE WHEN attempted_at >= :start AND attempted_at < :end THEN 1 END),
                      MAX(COALESCE(completed_at, attempted_at))
               FROM outreach_delivery_attempts""",
            {"start": start.timestamp(), "end": end.timestamp()},
        ).fetchone()
        if count >= cap or (last is not None and last > (now - MIN_DELIVERY_GAP).timestamp()):
            return None
        row = conn.execute(
            """UPDATE outreach SET status = 'sending', updated_at = ?
               WHERE id = ? AND status = 'scheduled' AND scheduled_at = ?
                 AND NOT EXISTS (SELECT 1 FROM outreach WHERE status = 'sending')
                 AND EXISTS (
                    SELECT 1 FROM contacts WHERE id = outreach.contact_id
                    AND do_not_contact = 0 AND email = outreach.approved_email AND email != ''
                 )
               RETURNING contact_id, subject, body, approved_email AS email""",
            (now.isoformat(), outreach_id, scheduled_at),
        ).fetchone()
        if row is None:
            return None
        attempt = conn.execute(
            """INSERT INTO outreach_delivery_attempts (outreach_id, recipient, attempted_at)
               VALUES (?, ?, ?) RETURNING id""",
            (outreach_id, row["email"], now.timestamp()),
        ).fetchone()[0]
    return {**dict(row), "attempt_id": attempt, "started_at": now}


def within_delivery_window(now: datetime) -> bool:
    return now.weekday() < 5 and WINDOW_START <= now.time() < WINDOW_END


def start_dispatch(outreach_id: int, attempt_id: int, now: datetime | None = None) -> bool:
    """Recheck approval and record the actual dispatch time after provider preparation."""
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        now = (now or datetime.now(TZ)).astimezone(TZ)
        if not within_delivery_window(now):
            return False
        cur = conn.execute(
            """UPDATE outreach_delivery_attempts AS a SET attempted_at = ?
               WHERE a.id = ? AND a.outreach_id = ? AND a.completed_at IS NULL
                 AND a.id = (SELECT MAX(id) FROM outreach_delivery_attempts WHERE outreach_id = ?)
                 AND EXISTS (SELECT 1 FROM outreach o JOIN contacts c ON c.id = o.contact_id
                             WHERE o.id = a.outreach_id AND o.status = 'sending'
                               AND c.do_not_contact = 0 AND c.email = o.approved_email
                               AND a.recipient = o.approved_email)""",
            (now.timestamp(), attempt_id, outreach_id, outreach_id),
        )
        return cur.rowcount == 1


def finish_delivery(
    outreach_id: int,
    attempt_id: int,
    status: str,
    *,
    now: datetime | None = None,
    message_id: str | None = None,
    thread_id: str | None = None,
) -> None:
    """Resolve a claimed send. Reschedule only when the provider call was never attempted."""
    if status not in ("sent", "scheduled", "delivery_review", "stopped", "drafted"):
        raise ValueError(f"invalid delivery outcome: {status}")
    now = now or datetime.now(TZ)
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if status == "scheduled":
            contact = conn.execute(
                """SELECT c.do_not_contact, c.email, o.approved_email FROM outreach o
                   JOIN contacts c ON c.id = o.contact_id WHERE o.id = ?""",
                (outreach_id,),
            ).fetchone()
            if contact is None or contact["do_not_contact"]:
                status = "stopped"
            elif contact["email"] != contact["approved_email"]:
                status = "drafted"
        fields: dict[str, str | None] = {"status": status, "updated_at": now.isoformat()}
        if status == "sent":
            fields.update(
                sent_at=now.isoformat(), gmail_message_id=message_id, gmail_thread_id=thread_id
            )
        elif status == "drafted":
            fields.update(scheduled_at=None, approved_email=None)
        sets = ", ".join(f"{key} = ?" for key in fields)
        cur = conn.execute(
            f"""UPDATE outreach SET {sets} WHERE id = ? AND status = 'sending'
                  AND ? = (SELECT MAX(id) FROM outreach_delivery_attempts WHERE outreach_id = ?)""",
            (*fields.values(), outreach_id, attempt_id, outreach_id),
        )
        if not cur.rowcount:
            raise OutreachRefused("the send is no longer in progress")
        if status in ("sent", "delivery_review"):
            conn.execute(
                "UPDATE outreach_delivery_attempts SET completed_at = ? WHERE id = ?",
                (now.timestamp(), attempt_id),
            )
        else:
            conn.execute("DELETE FROM outreach_delivery_attempts WHERE id = ?", (attempt_id,))


def resolve_delivery(outreach_id: int, previous: str, return_to_draft: bool) -> None:
    """Close a reviewed send or return it to the draft queue for fresh approval."""
    if previous not in ("sending", "delivery_review"):
        raise OutreachRefused("only an unresolved send can be reviewed")
    now = _now()
    with connect() as conn:
        if return_to_draft:
            cur = conn.execute(
                """UPDATE outreach SET status = 'drafted', scheduled_at = NULL, approved_email = NULL,
                   updated_at = ? WHERE id = ? AND status = ?
                   AND EXISTS (SELECT 1 FROM contacts WHERE id = outreach.contact_id AND do_not_contact = 0)""",
                (now, outreach_id, previous),
            )
        else:
            cur = conn.execute(
                "UPDATE outreach SET status = 'stopped', updated_at = ? WHERE id = ? AND status = ?",
                (now, outreach_id, previous),
            )
        if not cur.rowcount:
            raise OutreachRefused("the send status or contact changed")
        if previous == "sending":
            # No completion was recorded, so preserve the cooldown from the time of review.
            conn.execute(
                """UPDATE outreach_delivery_attempts SET completed_at = ?
                   WHERE id = (SELECT MAX(id) FROM outreach_delivery_attempts WHERE outreach_id = ?)
                     AND completed_at IS NULL""",
                (datetime.fromisoformat(now).timestamp(), outreach_id),
            )


def edit_draft(outreach_id: int, subject: str | None = None, body: str | None = None) -> None:
    """Change a draft's text by hand. Only drafts can be edited; approve again after.

    The summary is kept: a rewrite with Jarvie starts from your edited text anyway.
    """
    current = _editable(outreach_id)
    subject, body = subject or current["subject"], body or current["body"]
    if (subject, body) == (current["subject"], current["body"]):
        return  # nothing changed, so no new version
    with connect() as conn:
        cur = conn.execute(
            """UPDATE outreach SET subject = ?, body = ?, updated_at = ?
               WHERE id = ? AND status = 'drafted'""",
            (subject, body, _now(), outreach_id),
        )
        if not cur.rowcount:
            raise OutreachRefused("only drafts can be edited")
        _record(conn, outreach_id, "you")


def revise(outreach_id: int, subject: str, body: str, summary: dict, instruction: str) -> None:
    """Replace a draft with Jarvie's rewrite, keeping the old one as a version."""
    with connect() as conn:
        cur = conn.execute(
            """UPDATE outreach SET subject = ?, body = ?, summary = ?, updated_at = ?
               WHERE id = ? AND status = 'drafted'""",
            (subject.strip(), body.strip(), dumps(summary), _now(), outreach_id),
        )
        if not cur.rowcount:
            raise OutreachRefused("only drafts can be edited")
        _record(conn, outreach_id, "jarvie", instruction)


def revisions(outreach_id: int) -> list[dict]:
    """Every version of a draft, oldest first."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM outreach_revisions WHERE outreach_id = ? ORDER BY id", (outreach_id,)
        ).fetchall()
    return [_decode(r) for r in rows]


def restore(outreach_id: int, revision_id: int) -> None:
    """Go back to an earlier version (itself saved as a new version, so it can be undone)."""
    _editable(outreach_id)
    old = next((r for r in revisions(outreach_id) if r["id"] == revision_id), None)
    if old is None:
        raise OutreachRefused(f"no version {revision_id} of this draft")
    with connect() as conn:
        cur = conn.execute(
            """UPDATE outreach SET subject = ?, body = ?, summary = ?, updated_at = ?
               WHERE id = ? AND status = 'drafted'""",
            (old["subject"], old["body"], dumps(old["summary"]), _now(), outreach_id),
        )
        if not cur.rowcount:
            raise OutreachRefused("only drafts can be edited")
        _record(conn, outreach_id, "you", f"went back to version {revision_id}")


def queue(status: str | None = None) -> list[dict]:
    """Emails with the person's name, email and company, oldest first."""
    sql = """SELECT outreach.*, contacts.name, contacts.email, contacts.company
             FROM outreach JOIN contacts ON contacts.id = outreach.contact_id"""
    args: tuple = ()
    if status:
        if status not in TRANSITIONS:
            raise ValueError(f"status must be one of {sorted(TRANSITIONS)}")
        sql += " WHERE outreach.status = ?"
        args = (status,)
    sql += " ORDER BY outreach.id"
    with connect() as conn:
        return [_decode(r) for r in conn.execute(sql, args).fetchall()]
