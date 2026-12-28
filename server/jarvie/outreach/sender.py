"""Sending approved emails: scheduling, sending, and noticing replies and bounces.

Only emails you approved on the dashboard are ever sent. Sending is a dry run (nothing
leaves your machine; would-be sends are written to ~/jarvie-data/outbox_dry_run.jsonl)
until server/.env has CAREER_SEND_ENABLED=1, and then goes out from your own Gmail.

Approved emails get send times spread over weekday business hours, at most
CAREER_DAILY_SEND_CAP per day (default 15), 20-60 minutes apart, so a batch doesn't
land all at once or trip Gmail's spam limits.

One-time Gmail sign-in (opens a browser):  .venv/bin/python -m jarvie.outreach.sender --auth
"""

import base64
import json
import os
import random
from collections.abc import Callable
from datetime import date, datetime, timedelta
from email.mime.text import MIMEText
from typing import Protocol

from dotenv import dotenv_values
from google_auth_httplib2 import AuthorizedHttp
from loguru import logger

from .. import config
from ..config import TZ
from . import messages
from .messages import WINDOW_END, WINDOW_START

GMAIL_SCOPES = [
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/gmail.readonly",  # to notice replies and bounces
]


class Mailer(Protocol):
    dry_run: bool

    def send(self, to: str, subject: str, body: str) -> tuple[str, str]:
        """Send one email and return its IDs. Raise SendNotAttempted only before dispatch."""
        ...

    def thread_state(self, thread_id: str) -> str | None:
        """'replied', 'bounced', or None if nothing new."""
        ...


class SendNotAttempted(Exception):
    """Failure before any operation that could deliver the message."""


class _GmailSendTransport:
    def __init__(self, http, send_uri: str, verify: Callable[[], None]):
        self.http = http
        self.send_uri = send_uri
        self.verify = verify

    def request(self, uri, method="GET", **kwargs):
        # OAuth also uses this transport. Validate only the Gmail send, after auth.
        if uri == self.send_uri and method == "POST":
            self.verify()
        return self.http.request(uri, method, **kwargs)


class DryRunMailer:
    """Records what would be sent, sends nothing."""

    dry_run = True

    def __init__(self, path=None):
        self.path = path or (config.DATA_DIR / "outbox_dry_run.jsonl")

    def send(self, to, subject, body):
        n = random.randrange(10**8)
        with open(self.path, "a") as f:
            f.write(
                json.dumps(
                    {"to": to, "subject": subject, "body": body, "at": datetime.now(TZ).isoformat()}
                )
                + "\n"
            )
        return f"dryrun-{n}", f"dryrun-thread-{n}"

    def thread_state(self, thread_id):
        return None


class GmailMailer:
    """Sends from your Gmail via the Gmail API, with its own token (gmail_token.json),
    separate from the read-only calendar token, so calendar access is unaffected."""

    dry_run = False

    def __init__(self):
        self._service = None
        self._me = None

    def service(self):
        if self._service is None:
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow
            from googleapiclient.discovery import build

            token = config.DATA_DIR / "gmail_token.json"
            creds = None
            if token.exists():
                creds = Credentials.from_authorized_user_file(str(token), GMAIL_SCOPES)
            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                else:
                    flow = InstalledAppFlow.from_client_secrets_file(
                        str(config.GOOGLE_CREDENTIALS), GMAIL_SCOPES
                    )
                    creds = flow.run_local_server(port=0)
                token.write_text(creds.to_json())
            self._service = build("gmail", "v1", credentials=creds, cache_discovery=False)
        return self._service

    def me(self) -> str:
        if self._me is None:
            self._me = self.service().users().getProfile(userId="me").execute()["emailAddress"]
        return self._me

    def send(
        self,
        to,
        subject,
        body,
        *,
        dispatch_day: date | None = None,
        check: Callable[[], None] | None = None,
    ):
        try:
            msg = MIMEText(body)
            msg["To"], msg["Subject"] = to, subject
            raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()
            request = self.service().users().messages().send(userId="me", body={"raw": raw})
        except Exception as exc:
            raise SendNotAttempted("could not prepare the Gmail send") from exc

        def verify_dispatch():
            if check is not None:
                check()
            now = datetime.now(TZ)
            if not messages.within_delivery_window(now) or (
                dispatch_day is not None and now.date() != dispatch_day
            ):
                raise SendNotAttempted("the delivery window changed while preparing the Gmail send")

        http = request.http
        if isinstance(http, AuthorizedHttp):
            transport = _GmailSendTransport(http.http, request.uri, verify_dispatch)
            sent = request.execute(http=AuthorizedHttp(http.credentials, http=transport))
        else:
            verify_dispatch()
            sent = request.execute()
        return sent["id"], sent["threadId"]

    def thread_state(self, thread_id):
        thread = (
            self.service()
            .users()
            .threads()
            .get(userId="me", id=thread_id, format="metadata", metadataHeaders=["From"])
            .execute()
        )
        return classify_thread(thread, self.me())


def classify_thread(thread: dict, me: str) -> str | None:
    """From a Gmail thread (metadata format): did anyone reply, or did it bounce?"""
    senders = [
        next(
            (h["value"] for h in m.get("payload", {}).get("headers", []) if h["name"] == "From"), ""
        )
        for m in thread.get("messages", [])[1:]
    ]
    if any("mailer-daemon" in s.lower() or "postmaster" in s.lower() for s in senders):
        return "bounced"
    if any(me.lower() not in s.lower() for s in senders if s):
        return "replied"
    return None


def sending_enabled() -> bool:
    """Whether server/.env turns real sending on right now.

    Reads the file, not the environment: a process keeps the values it started with, so the
    dashboard and a running worker could otherwise disagree about whether mail is real.
    """
    if os.getenv("PYTHON_DOTENV_DISABLED"):  # isolated runs must never send
        return False
    return dotenv_values(config.ENV_FILE).get("CAREER_SEND_ENABLED") == "1"


def default_mailer() -> Mailer:
    if sending_enabled():
        return GmailMailer()
    return DryRunMailer()


def daily_cap() -> int:
    return int(os.getenv("CAREER_DAILY_SEND_CAP", "15"))


def _next_slot(t: datetime) -> datetime:
    """t, moved forward into the next weekday sending window if it's outside one."""
    while True:
        if t.weekday() >= 5:  # Saturday/Sunday -> Monday morning
            t = datetime.combine(t.date() + timedelta(days=7 - t.weekday()), WINDOW_START, TZ)
        elif t.time() < WINDOW_START:
            t = datetime.combine(t.date(), WINDOW_START, TZ)
        elif t.time() >= WINDOW_END:
            t = datetime.combine(t.date() + timedelta(days=1), WINDOW_START, TZ)
        else:
            return t


def schedule_approved(now: datetime | None = None, rng: random.Random | None = None) -> list[int]:
    """Give every approved email a send time. Returns the ids scheduled."""
    cap = daily_cap()
    if cap <= 0:
        return []
    now = (now or datetime.now(TZ)).astimezone(TZ)
    rng = rng or random.Random()
    taken = [
        datetime.fromisoformat(m["scheduled_at"])
        for m in messages.queue()
        if m["status"] in ("scheduled", "sending", "delivery_review", "sent", "replied", "bounced")
        and m["scheduled_at"]
    ]
    per_day: dict = {}
    for t in taken:
        per_day[t.date()] = per_day.get(t.date(), 0) + 1
    cursor = max([now, *taken])
    scheduled = []
    for m in messages.queue("approved"):
        t = _next_slot(
            cursor + timedelta(minutes=rng.randint(20, 60)) if taken or scheduled else cursor
        )
        while per_day.get(t.date(), 0) >= cap:
            t = _next_slot(datetime.combine(t.date() + timedelta(days=1), WINDOW_START, TZ))
        try:
            messages.set_status(m["id"], "scheduled", scheduled_at=t.isoformat())
        except messages.OutreachRefused:
            continue  # The draft or contact changed since this tick read it.
        per_day[t.date()] = per_day.get(t.date(), 0) + 1
        cursor = t
        scheduled.append(m["id"])
    return scheduled


def send_due(mailer: Mailer, now: datetime | None = None) -> list[int]:
    """Send at most one due email if the current delivery window and allowance permit."""
    cap = daily_cap()
    when = (now or datetime.now(TZ)).astimezone(TZ)
    if cap <= 0 or not messages.within_delivery_window(when):
        return []
    for m in messages.queue("scheduled"):
        if datetime.fromisoformat(m["scheduled_at"]) > when:
            continue
        delivery = messages.claim_delivery(m["id"], m["scheduled_at"], cap, now)
        if delivery is None:
            continue
        claim = (m["id"], delivery["attempt_id"])

        def check():
            if not messages.start_dispatch(*claim, now=now):
                raise SendNotAttempted("the delivery window, approval, or contact changed")

        try:
            payload = (delivery["email"], delivery["subject"], delivery["body"])
            if isinstance(mailer, GmailMailer):
                message_id, thread_id = mailer.send(
                    *payload, dispatch_day=delivery["started_at"].date(), check=check
                )
            else:
                check()
                message_id, thread_id = mailer.send(*payload)
        except SendNotAttempted as exc:
            messages.finish_delivery(*claim, "scheduled", now=now)
            logger.warning("outreach {} send not attempted: {}", m["id"], exc)
            continue
        except Exception:
            messages.finish_delivery(*claim, "delivery_review", now=now)
            logger.warning("outreach {} delivery outcome is unknown", m["id"])
            return []
        messages.finish_delivery(
            *claim, "sent", now=now, message_id=message_id, thread_id=thread_id
        )
        logger.info("outreach {} sent{}", m["id"], " (dry run)" if mailer.dry_run else "")
        return [m["id"]]
    return []


def check_replies(mailer: Mailer) -> dict[int, str]:
    """Mark sent emails replied or bounced. Returns {outreach_id: new status}."""
    changed = {}
    for m in messages.queue("sent"):
        if not m["gmail_thread_id"] or m["gmail_thread_id"].startswith("dryrun-"):
            continue
        state = mailer.thread_state(m["gmail_thread_id"])
        if state:
            messages.set_status(m["id"], state)
            changed[m["id"]] = state
    return changed


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Outreach sending utilities.")
    parser.add_argument("--auth", action="store_true", help="sign in to Gmail once")
    args = parser.parse_args()
    if args.auth:
        print("Signed in as", GmailMailer().me())


if __name__ == "__main__":
    main()
