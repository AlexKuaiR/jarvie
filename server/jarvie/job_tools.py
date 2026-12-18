"""Voice/text tools for search briefs and background jobs, shared by career and outreach.

Typed messages from the localhost text box reach the same conversation as speech, so
these tools serve both: a brief started by voice can be finished by typing, and the
dashboard edits the same brief in the database.
"""

import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from weakref import WeakKeyDictionary

from pipecat.services.llm_service import FunctionCallParams

from . import briefs, config, jobs
from .memory import store as memory_store

# The only (brief kind, question) pairs a memory may fill: descriptive preferences, never
# consent, spending or volume choices. A memory's key is "<kind>.<question>".
PREFILL_ALLOWED = (
    ("discover_postings", "term"),
    ("discover_postings", "min_prestige"),
    ("discover_postings", "include_companies"),
    ("discover_postings", "exclude_companies"),
    ("discover_postings", "notes"),
    ("find_contacts", "roles"),
    ("find_contacts", "schools"),
    ("find_contacts", "purpose"),
)
PREFILL_KEYS = tuple(f"{kind}.{question}" for kind, question in PREFILL_ALLOWED)


def _remembered(kind: str) -> dict:
    """Allowlisted answers from non-sensitive memories, skipping any that don't fit."""
    summaries = {m.key: m.summary for m in memory_store.list() if m.key}  # list() omits sensitive
    found = {}
    for question in briefs.QUESTIONS.get(kind, ()):
        summary = summaries.get(f"{kind}.{question.key}")
        if (kind, question.key) not in PREFILL_ALLOWED or summary is None:
            continue
        try:
            value = briefs._coerce(question, summary)
        except briefs.BriefError:
            continue  # a bad memory must not stop the brief from opening
        # [] is a real answer ("no preference"), unless only a company description was dropped.
        if not (value == [] and question.type == "names" and briefs.company_names(summary)[1]):
            found[question.key] = value
    return found


def _brief_prefill(kind: str) -> dict:
    """Answers already known from your career profile or memories, so Jarvie doesn't re-ask."""
    from .career import profile  # imported here so outreach works without a profile

    remembered = _remembered(kind)
    try:
        # Read once, so the values and the "did you set it" check below can't disagree.
        text = config.CAREER_PROFILE.read_text()
        snapshot = SimpleNamespace(exists=lambda: True, read_text=lambda: text)
        p = profile.load(cast(Path, snapshot))
    except (FileNotFoundError, profile.ProfileError):
        return remembered
    if kind == "find_contacts":
        # Only worth asking which resume to use when there's more than one.
        return {**remembered, **({"resume": ""} if len(p.resumes) == 1 else {})}
    if kind != "discover_postings":
        return remembered
    # load() reports 1 when the file has no min_prestige, so ask the file whether you set it.
    if "min_prestige" in tomllib.loads(text):
        remembered.pop("min_prestige", None)
    return {
        "kinds": p.kinds,
        "fields": p.fields,
        "locations": p.locations,
        "paid_only": p.paid_only,
        "min_prestige": p.min_prestige,
        **remembered,
    }


_submitted = WeakKeyDictionary()


async def _report_brief(params: FunctionCallParams, result: dict) -> None:
    context = getattr(params, "context", None)
    if context is not None and result.get("started"):
        _submitted[context] = result["job_id"]
    await params.result_callback(result)


async def start_brief(
    params: FunctionCallParams, kind: str, answers: dict | None = None, start: bool = False
):
    """Create a search brief and optionally queue it in the same call.

    For a request to run a search now, pass start=true at the top level. Missing
    required answers keep the brief open. Ask only the remaining questions and
    continue with answer_brief. Reuse an open brief of the same kind if available.

    For discover_postings, always pass the requested position type in answers.kinds:
    ["internship"] for internships, ["research"] for research, or both. Include
    all stated preferences even when the profile supplies defaults. Ask about
    search_beyond_boards and ai_score if unspecified. Never infer AI consent.
    For example, "start a search for five biotech internships, include the web
    and score all" maps to {"kind":"discover_postings","start":true,"answers":{
    "kinds":["internship"],"fields":["biotech"],"max_results":5,
    "search_beyond_boards":true,"ai_score":"all"}}.

    Args:
        kind: "discover_postings" for positions or "find_contacts" for people.
        answers: Include kinds, fields, term, max_results and both AI choices when stated.
        start: True when asked to run now. False when only gathering preferences.
    """
    try:
        brief_id = briefs.start(kind, prefill=_brief_prefill(kind))
    except briefs.BriefError as e:
        await params.result_callback({"error": str(e)})
        return
    result: dict = {"brief_id": brief_id}
    if answers:
        try:
            briefs.answer(brief_id, answers)
        except briefs.BriefError as e:
            result["error"] = f"{e}; the brief is open, fix that answer with answer_brief"
    try:
        result.update(_maybe_start(brief_id, start and "error" not in result))
    except briefs.BriefError as e:
        result["error"] = str(e)
    if "remaining" in result:
        result["questions"] = result.pop("remaining")
    await _report_brief(params, result)


async def answer_brief(
    params: FunctionCallParams,
    brief_id: int,
    answers: dict,
    channel: str = "voice",
    start: bool = False,
):
    """Record the user's answers to brief questions, in their words.

    Pass whatever the user said for each question key, e.g. {"term": "Summer 2027",
    "fields": "machine learning and biotech"}; lists and yes/no are understood. An
    answer replaces a pre-filled one. Record each answer as soon as the user gives it,
    before asking the next question. Company lists (include_companies,
    exclude_companies) must be a JSON list of names, e.g. ["Merck", "Johnson & Johnson"],
    never one sentence; put descriptions such as "big companies" or "promising startups"
    in notes. If the result has an error,
    explain it and ask again. When "remaining" has no required questions left, read
    the answers back in one sentence and offer to start.

    Pass start=true when the user has asked for the search to run: they said "start",
    "go", "yes", or their request already asked for results ("find them and draft
    emails"). It queues in this same call once nothing required is left. Use the
    returned status to distinguish queued work from running work.

    Args:
        brief_id: From start_brief or open_briefs.
        answers: Question key -> the user's answer.
        channel: "text" if the user typed (long pasted requests usually are), else "voice".
        start: True to start the search as soon as the required answers are in.
    """
    channel = channel if channel in briefs.CHANNELS else "voice"
    try:
        briefs.answer(brief_id, answers, channel)
        result = _maybe_start(brief_id, start, channel)
    except briefs.BriefError as e:
        await params.result_callback({"error": str(e)})
        return
    await _report_brief(params, result)


def _maybe_start(brief_id: int, start: bool, channel: str = "voice") -> dict:
    brief = briefs.get(brief_id)
    if brief is None:
        raise briefs.BriefError(f"no brief {brief_id}")
    if brief["status"] == "submitted":
        return {"answers": brief["answers"], **_submission_result(brief["job_id"])}
    if brief["status"] != "open":
        raise briefs.BriefError(f"brief {brief_id} is already {brief['status']}")
    remaining = briefs.unanswered(brief)
    missing = [q["key"] for q in remaining if q["required"]]
    if start and not missing:
        return {"answers": brief["answers"], **_submission_result(briefs.submit(brief_id, channel))}
    note = (
        f"Not started: still need {', '.join(missing)}."
        if missing
        else "Not started yet. Ask whether to start, then call submit_brief (or answer_brief "
        "with start=true)."
    )
    return {
        "answers": brief["answers"],
        "started": False,
        "remaining": remaining,
        "tell_user": note,
    }


def _submission_result(job_id: int) -> dict:
    job = jobs.get(job_id)
    if job is None:
        return {"started": False, "error": f"no job {job_id}"}
    status = job["status"]
    note = jobs.worker_note() if status == "queued" else {}
    return {"started": True, "job_id": job_id, "status": status, **note}


async def submit_brief(params: FunctionCallParams, brief_id: int):
    """Start the search described by a brief. It runs in the background.

    Call this once the user wants it to run: they agreed, or their request already
    asked for the results. Keep the returned job_id for job_status and tell the user the status.
    """
    try:
        job_id = briefs.submit(brief_id)
    except briefs.BriefError as e:
        await params.result_callback({"error": str(e)})
        return
    await _report_brief(params, _submission_result(job_id))


async def open_briefs(params: FunctionCallParams):
    """List searches whose questions aren't finished yet, so they can be continued.

    Call this when the user says "let's continue that search" or before starting a new
    brief of the same kind.
    """
    items = briefs.open_briefs()
    await params.result_callback(
        {
            "briefs": [
                {"brief_id": b["id"], "kind": b["kind"], "answers": b["answers"]} for b in items
            ]
        }
    )


async def job_status(params: FunctionCallParams, job_id: int | None = None, recent: bool = False):
    """How a background search or lookup is going, or the most recent ones.

    For "is my search done?" or "what did it find?", pass the submitted job_id.
    Without it, use this conversation's last submission. If the worker isn't running,
    say so. For a finished search, read its summary verbatim, including every failure
    and shortfall. Never invent counts or combine jobs. Use list_postings for details.
    For an interruption, direct the user to Jobs in the dashboard to review and retry.

    Args:
        job_id: The job_id returned when the search started.
        recent: True only for an explicit request to list recent jobs.
    """
    context = getattr(params, "context", None)
    if job_id is None and not recent and context is not None:
        job_id = _submitted.get(context)
    if job_id is not None:
        job = jobs.get(job_id)
        note = jobs.worker_note() if job and job["status"] == "queued" else {}
        await params.result_callback({"found": job is not None, "job": job and _brief(job), **note})
        return
    items = jobs.recent(5)
    note = jobs.worker_note() if any(j["status"] == "queued" for j in items) else {}
    await params.result_callback({"jobs": [_brief(j) for j in items], **note})


def _brief(job: dict) -> dict:
    result = {
        "job_id": job["id"],
        "kind": job["kind"],
        "status": job["status"],
        "result": job["result"],
        "error": job["error"],
        "cost_usd": round(job["cost_usd"], 2),
    }
    if reason := jobs.interruption_reason(job):
        result["interruption_reason"] = reason
    return result


JOB_TOOLS = [start_brief, answer_brief, submit_brief, open_briefs, job_status]
