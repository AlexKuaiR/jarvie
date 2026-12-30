"""The research agent: reads postings, scores them against your profile, finds more.

It runs in the worker, not the voice bot. The model saves postings only through
save_posting(), whose arguments are validated like any other write. Some of its raw text
still reaches the voice model through job_status: for a URL or pasted posting, up to 500
characters as the job's "note", or 300 in the "nothing saved" error.
"""

import asyncio
import os
from collections.abc import Callable
from dataclasses import dataclass, field

from loguru import logger

from ..cli_models import SubscriptionLimit
from ..llm import AgentModel, LLMError, Usage, cached_system
from . import postings
from .ingest import criteria_from, ingest, save_candidate
from .profile import CareerProfile

# Passes a search makes over its postings: enough to retry and replace, and a hard stop,
# because subscription runs cost $0 and the job budget would never end them.
MAX_SCORING_ROUNDS = 4
# Tries a posting gets before it's marked failed and replaced.
ATTEMPTS_PER_POSTING = 2
# Failed model calls in a row that end scoring; past this it isn't one bad posting.
MAX_FAILED_CALLS_IN_A_ROW = 2
# Web results when you didn't give a number. Searches default to 25 board results, which
# costs nothing; 25 from the web would be a much bigger model run than you asked for.
DEFAULT_WEB_CAP = 8

# Written-out definitions so scores mean the same thing on every run.
RUBRIC = """\
Score every posting on these 1-5 scales, each with a one-sentence reason.

prestige (how much the name helps a resume in this field):
  5 = top-tier lab or company known across the field (e.g. DeepMind, Broad Institute)
  4 = widely respected, competitive brand or well-known lab at a top university
  3 = solid, recognizable company or established lab
  2 = small or little-known company/lab with some track record
  1 = unknown, or no information
competitiveness (how hard it is to get):
  5 = extremely selective (well under 2% / very large applicant pools, multi-round)
  4 = highly selective, usually technical interviews or an OA plus interviews
  3 = moderately selective
  2 = some screening
  1 = open or nearly so
ownership (who owns what you make, and can you publish or show it):
  5 = you can publish/open-source; the agreement is limited to work done on the job
  3 = standard employer IP agreement; publication needs approval; or unknown
  1 = claims rights to outside or personal work, or forbids showing any of it
fit_score: 0 to 1, how well it matches the candidate's profile and requirements below.
  Lower it for dealbreakers, missing required skills, or a graduation-date mismatch.
Only state facts the posting or a source you read supports; write "unknown" otherwise.
"""


def system_prompt(profile: CareerProfile) -> list[dict]:
    requirements = (
        f"Graduation: {profile.graduation:%B %Y} (window ±{profile.graduation_window_months} months)\n"
        f"Fields wanted: {', '.join(profile.fields)}\n"
        f"Kinds: {', '.join(profile.kinds)}\n"
        f"Paid only: {profile.paid_only} (min hourly pay {profile.min_hourly_pay or 'any'})\n"
        f"Locations: {', '.join(profile.locations) or 'any'}\n"
        f"Minimum prestige: {profile.min_prestige}\n"
        f"Dealbreakers: {'; '.join(profile.dealbreakers) or 'none'}\n"
    )
    stable = (
        "You research internships and research positions for one student and save "
        "structured results with the save_posting tool. Be accurate over complete: use "
        "null or 'unknown' rather than guessing. Never invent postings, pay, deadlines or "
        "requirements. Use web_search sparingly, only to check prestige, ownership/IP "
        "terms or missing facts. Application process steps use these words: oa, "
        "interview, essays, cover_letter, referral, portfolio, transcript.\n\n"
        f"{RUBRIC}\n## Candidate requirements\n{requirements}\n"
    )
    if len(profile.resumes) == 1:
        stable += f"## Candidate resume\n{profile.resume_text()}"
    else:
        # Several resumes (e.g. swe, mle, qr): score fit against the one the student would
        # send, and record which, so cover letters and the apply assistant use it too.
        stable += (
            "## Candidate resumes\nThe student has one resume per kind of role. Judge fit "
            "against the resume that best matches each posting, and pass its name as "
            "`resume` to save_posting.\n\n" + profile.labeled_resumes()
        )
    return cached_system(stable)


@dataclass
class SaveLog:
    saved: list[int] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    new: list[int] = field(default_factory=list)  # only tracked when there's a limit
    newly_scored: set[int] = field(default_factory=set)
    already_known: list[int] = field(default_factory=list)


def make_save_posting(
    log: SaveLog,
    job_id: int | None,
    source: str,
    resume_names: tuple[str, ...] = (),
    limit: int | None = None,
    requested_term: str = "",
    board_ids: list[int] | None = None,
):
    """Build the save_posting tool the agent calls; it writes through postings.save().

    limit caps new postings for a web search. Going over it returns "not saved", not an
    error: the call wasn't wrong, so there's nothing for the model to repair.
    """

    def reject(reason: str) -> str:
        log.errors.append(reason)
        return f"error: {reason}"

    def save_posting(
        company: str,
        title: str,
        url: str | None = None,
        posting_id: int | None = None,
        kind: str = "internship",
        location: str | None = None,
        deadline: str | None = None,
        fields: list[str] | None = None,
        paid: bool | None = None,
        pay: str | None = None,
        grad_window: str | None = None,
        prestige: int | None = None,
        prestige_reason: str | None = None,
        competitiveness: int | None = None,
        competitiveness_reason: str | None = None,
        ownership: int | None = None,
        ownership_reason: str | None = None,
        skills: list[str] | None = None,
        process: list[str] | None = None,
        fit_score: float | None = None,
        fit_reasons: str | None = None,
        ats: str | None = None,
        resume: str | None = None,
        term: str | None = None,
    ) -> str:
        """Save or update one posting with your scores. Call once per posting.

        Args:
            company: Company or lab name.
            title: Position title.
            url: The posting's URL, if it has one.
            posting_id: The id given in the prompt when updating a posting already saved.
            kind: "internship" or "research".
            location: As written, e.g. "Berkeley, CA" or "Remote".
            deadline: "YYYY-MM-DD", or null if not stated.
            fields: From: machine learning, software engineering, biology, biotech, quant.
            paid: true, false, or null if not stated.
            pay: Pay as written, e.g. "$45/hr".
            grad_window: Graduation dates accepted, as written.
            prestige: 1-5 per the rubric.
            prestige_reason: One sentence.
            competitiveness: 1-5 per the rubric.
            competitiveness_reason: One sentence.
            ownership: 1-5 per the rubric.
            ownership_reason: One sentence.
            skills: Skills the application requires or prefers.
            process: Steps, e.g. ["oa", "interview", "essays"].
            fit_score: 0 to 1.
            fit_reasons: Two or three sentences on fit, naming any dealbreaker.
            ats: How you apply: greenhouse, lever, ashby, workday, handshake, email, other.
            term: Recruiting term explicitly stated by the source, e.g. Summer 2027. Otherwise omit.
            resume: Name of the student's resume you judged fit against (if they have several).
        """
        values = {
            k: v
            for k, v in {
                "url": url,
                "kind": kind,
                "location": location,
                "deadline": deadline,
                "fields": fields,
                "paid": paid,
                "pay": pay,
                "grad_window": grad_window,
                "prestige": prestige,
                "prestige_reason": prestige_reason,
                "competitiveness": competitiveness,
                "competitiveness_reason": competitiveness_reason,
                "ownership": ownership,
                "ownership_reason": ownership_reason,
                "skills": skills,
                "process": process,
                "fit_score": fit_score,
                "fit_reasons": fit_reasons,
                "ats": ats,
            }.items()
            if v is not None
        }
        if fit_score is not None and not 0 <= fit_score <= 1:
            return reject("fit_score must be between 0 and 1")
        if resume is not None and resume not in resume_names:
            return reject(f"resume must be one of {', '.join(resume_names) or 'none'}")
        known = False
        if limit is not None:
            if term is not None and not isinstance(term, str):
                return reject("recruiting term must be text")
            terms = [term.strip()] if term and term.strip() else postings.title_terms(title)
            if requested_term and not postings.compatible(terms, [requested_term]):
                return reject("different recruiting term")
            if terms:
                values["terms"] = terms
            same = (
                postings.get(posting_id)
                if posting_id is not None
                else postings.find_same_role(company, title, location, url, terms)
            )
            if same:
                if posting_id is not None and not postings.compatible(same["terms"], terms):
                    return reject("different recruiting term")
                posting_id = same["id"]
                known = same["found_by_job"] != job_id or posting_id in (board_ids or [])
                if same["terms"]:
                    values.pop("terms", None)
        if limit is not None and not known and len(set(log.new)) >= limit:
            return f"not saved: already have the {limit} new postings asked for"
        try:
            if posting_id is not None:
                values.pop("url", None)  # keep the URL the posting was saved with
                if not postings.update(posting_id, **values):
                    return reject(f"no posting {posting_id}")
                pid = posting_id
            else:
                pid = postings.save(company, title, source, found_by_job=job_id, **values)
        except ValueError as e:
            log.errors.append(str(e))
            return f"error: {e}"
        if resume is not None and len(resume_names) > 1:
            postings.set_resume(pid, resume, only_if_unset=True)  # never override your pick
        log.saved.append(pid)
        if limit is not None:
            (log.already_known if known else log.new).append(pid)
            if fit_score is not None and (not same or same["fit_score"] is None):
                log.newly_scored.add(pid)
        return f"saved posting {pid}"

    return save_posting


def score_posting(
    job: dict, get_model: Callable[[], AgentModel], profile: CareerProfile, spend: Usage
) -> dict:
    """Score postings: saved ones (posting_ids), or one new one from a URL or pasted text
    (e.g. from Handshake), which is read, scored and saved."""
    params = job["params"]
    if params.get("posting_ids"):
        found = [postings.get(int(i)) for i in params["posting_ids"]]
        missing = [i for i, p in zip(params["posting_ids"], found) if p is None]
        if missing:
            raise ValueError(f"no postings {missing}")
        log = SaveLog()
        stopped = score_saved(found, get_model(), profile, spend, job["id"], log)
        return {"scored": sorted(set(log.saved)), "errors": log.errors, "stopped_early": stopped}
    log = SaveLog()
    if params.get("url"):
        source = "handshake" if "joinhandshake.com" in params["url"] else "web"
        prompt = (
            f"Read this posting with web_fetch and save it with save_posting: {params['url']}\n"
            "If the page needs a login or has no posting on it, don't save anything; say so."
        )
        fetches = 2
    elif params.get("text"):
        source = "handshake" if "handshake" in params["text"].lower() else "web"
        prompt = (
            "The user pasted this posting. Save it with save_posting (no url).\n\n"
            f"<posting>\n{params['text'][:30000]}\n</posting>"
        )
        fetches = 0
    else:
        raise ValueError("score_posting needs posting_ids, a url or text")
    result = get_model().run(
        system_prompt(profile),
        prompt,
        [make_save_posting(log, job["id"], source, tuple(profile.resumes))],
        web_search=3,
        web_fetch=fetches,
    )
    spend.add(result.usage)
    if not log.saved:
        # Nothing saved is a failure (e.g. a page that needs login or loads by script),
        # so the job shows "failed" with the reason instead of a misleading "done".
        hint = " Paste the posting's text instead." if params.get("url") else ""
        raise ValueError(f"nothing saved: {result.text[:300]}{hint}")
    return {"saved": log.saved, "errors": log.errors, "note": result.text[:500]}


def scoring_prompt(chunk: list[dict], notes: str = "") -> str:
    listing = "\n\n".join(
        f"### posting_id {p['id']}: {p['title']} at {p['company']} ({p['location'] or 'location?'})\n"
        f"url: {p['url']}\n{(p['raw_text'] or '')[:2500]}"
        for p in chunk
    )
    return (
        "Score each posting below and call save_posting once per posting with its "
        f"posting_id. Extra notes from the user: {notes or 'none'}.\n\n{listing}"
    )


def score_saved(
    items: list[dict],
    model: AgentModel,
    profile: CareerProfile,
    spend: Usage,
    job_id: int | None,
    log: SaveLog,
    notes: str = "",
) -> bool:
    """Score saved postings, 8 per model call, until the job budget runs out.
    Returns True if it stopped early for the budget."""
    system = system_prompt(profile)
    names = tuple(profile.resumes)
    budget = _budget()
    for start in range(0, len(items), 8):
        if spend.cost_usd >= budget:
            return True
        prompt = scoring_prompt(items[start : start + 8], notes)
        result = model.run(
            system, prompt, [make_save_posting(log, job_id, "web", names)], web_search=4
        )
        spend.add(result.usage)
    return False


def _budget() -> float:
    return float(os.getenv("CAREER_JOB_BUDGET_USD", "3.00"))


def _has_score(posting_id: int) -> bool:
    p = postings.get(posting_id)
    return p is not None and p["fit_score"] is not None


def _label(p: dict) -> str:
    return f"{p['title']} at {p['company']}"


@dataclass
class ScoringOutcome:
    scored: list[int] = field(default_factory=list)
    failed: list[dict] = field(default_factory=list)
    replacements: list[int] = field(default_factory=list)
    stopped_for_budget: bool = False
    hit_round_limit: bool = False
    model_error: str | None = None  # set when repeated failed calls ended scoring


def score_to_target(
    candidates: list[dict],
    take_reserve: Callable[[int], list[dict]],
    target: int,
    model: AgentModel,
    profile: CareerProfile,
    spend: Usage,
    job_id: int | None,
    log: SaveLog,
    notes: str = "",
) -> ScoringOutcome:
    """Score postings until target of them have a score, retrying and replacing failures.

    A posting counts only once its row has a fit score: the model can skip a posting, or
    save one without scoring it, and neither raises anything. Replacements come from
    candidates past the first target, then from take_reserve.
    """
    outcome = ScoringOutcome()
    queue = list(candidates)
    active: list[dict] = []
    attempts: dict[int, int] = {}
    reasons: dict[int, str] = {}
    failed_calls = 0
    last_error: LLMError | None = None
    first_batch = True

    def fail(p: dict) -> None:
        reason = reasons.get(p["id"], "the model returned no score")
        outcome.failed.append(
            {"posting_id": p["id"], "company": p["company"], "title": p["title"], "reason": reason}
        )

    for _ in range(MAX_SCORING_ROUNDS):
        wanted = target - len(outcome.scored) - len(active)
        if wanted > 0:
            fresh = queue[:wanted]
            queue = queue[wanted:]
            if len(fresh) < wanted:
                fresh += take_reserve(wanted - len(fresh))
            if not first_batch:
                outcome.replacements += [p["id"] for p in fresh]
            active += fresh
        first_batch = False
        if not active:
            break

        batch, active = active, []
        stop = False
        for start in range(0, len(batch), 8):
            chunk = batch[start : start + 8]
            if stop:
                active += chunk
                continue
            errors_before = len(log.errors)
            error = None
            try:
                outcome.stopped_for_budget = score_saved(
                    chunk, model, profile, spend, job_id, log, notes
                )
            except SubscriptionLimit:
                raise  # not this posting's fault: the worker requeues the job
            except LLMError as e:
                error = last_error = e
                failed_calls += 1
            else:
                failed_calls = 0
            if outcome.stopped_for_budget:  # checked before the call, so nothing was tried
                active += chunk
                stop = True
                continue
            rejected = "; ".join(log.errors[errors_before:])
            for p in chunk:
                if _has_score(p["id"]):
                    outcome.scored.append(p["id"])
                    continue
                attempts[p["id"]] = attempts.get(p["id"], 0) + 1
                if error or rejected:
                    reasons[p["id"]] = str(error or rejected)[:200]
                if attempts[p["id"]] >= ATTEMPTS_PER_POSTING:
                    fail(p)
                else:
                    active.append(p)
            if failed_calls >= MAX_FAILED_CALLS_IN_A_ROW:
                outcome.model_error = str(last_error)
                stop = True
        if stop:
            break
    else:
        outcome.hit_round_limit = len(outcome.scored) < target

    for p in active:
        if p["id"] in attempts:
            fail(p)
    if last_error is not None and not outcome.scored:
        raise last_error  # e.g. no key or not signed in: the job should fail and say so
    return outcome


def _search_summary(
    requested: int,
    number_given: bool,
    web_cap: int,
    target: int,
    board_saved: int,
    board_scored: int,
    outcome: ScoringOutcome,
    skipped: int,
    board_errors: list[str],
    beyond: bool,
    from_web: int,
    web_unscored: int,
    web_error: str | None,
    budget_stopped: bool,
    board_known: int,
    web_known: int,
    web_enriched: int,
    duplicates: int,
    save_errors: int,
) -> str:
    """Exactly what a search did, from its counts: the chatbot and dashboard show this."""
    parts = [
        f"You asked for {requested}." if number_given else f"No number given, so up to {requested}."
    ]
    parts.append(f"New listings from job boards: {board_saved - board_known}.")
    if board_known:
        parts.append(f"Previously saved listings included for review: {board_known}.")
    if target:
        parts.append(f"AI scored {board_scored} of {target} targeted board listings.")
    elif board_saved:
        parts.append("No AI scoring requested for board listings.")
    if duplicates:
        parts.append(f"Removed {duplicates} duplicate board listings.")
    if skipped:
        parts.append(f"Skipped {skipped} already scored in earlier searches.")
    if outcome.failed:
        parts.append(f"Board scoring failures: {len(outcome.failed)}.")
    for f in outcome.failed:
        parts.append(f"{f['title']} at {f['company']} couldn't be scored ({f['reason']}).")
    if outcome.replacements:
        scored = [p for i in outcome.replacements if i in outcome.scored and (p := postings.get(i))]
        if scored:
            names = ", ".join(_label(p) for p in scored)
            parts.append(f"Scored as a replacement: {names}.")
    if board_scored < target:
        if outcome.model_error:
            parts.append(f"Scoring stopped after repeated errors: {outcome.model_error[:200]}.")
        elif outcome.stopped_for_budget:
            parts.append("Scoring stopped because the job budget ran out.")
        elif outcome.hit_round_limit:
            parts.append("Scoring stopped at the retry limit.")
        else:
            parts.append("No more matching postings to try.")
    elif board_saved < requested:
        parts.append("No more matching postings on the job boards.")
    if beyond:
        if web_error:
            parts.append(
                f"Web search saved {from_web} of up to {web_cap}, then failed: {web_error[:200]}."
            )
        elif budget_stopped and not from_web:
            parts.append("Web search didn't run because the job budget ran out.")
        else:
            parts.append(f"Web search saved {from_web} of up to {web_cap}.")
        if from_web:
            parts.append(f"AI scores on new web listings: {from_web - web_unscored} of {from_web}.")
        if web_known:
            parts.append(
                f"Existing listings revisited on the web: {web_known}. "
                f"{web_enriched} received their first AI score."
            )
    if save_errors:
        parts.append(f"{save_errors} save attempts failed.")
    if board_errors:
        parts.append(f"{len(board_errors)} job board(s) couldn't be read.")
    return " ".join(parts)


def discover_postings(
    job: dict,
    get_model: Callable[[], AgentModel],
    profile: CareerProfile,
    spend: Usage,
    http_client=None,
) -> dict:
    """A brief-driven search. Job boards first (free, no model); then, only as the brief
    allows, AI scores the top ai_score results (-1 = all) and, if search_beyond_boards,
    searches the open web for openings the boards don't list. With both off the model
    is never created, so the search works with no key and costs nothing."""
    params = job["params"]
    criteria = criteria_from(profile, params)
    max_results = int(params.get("max_results", 25))
    ai_score = int(params.get("ai_score", 0))
    beyond = bool(params.get("search_beyond_boards", False))
    number_given = bool(params.get("max_results_given", "max_results" in params))
    web_cap = max_results if number_given else min(max_results, DEFAULT_WEB_CAP)
    found = asyncio.run(
        ingest(
            profile,
            criteria,
            http_client,
            max_results=max_results,
            job_id=job["id"],
            skip_scored=True,
        )
    )

    log = SaveLog()
    board_ids = list(found["posting_ids"])
    board_known = set(found["known"])
    dropped = dict(found["dropped"])
    reserve = list(found["reserve"])

    def take_reserve(count: int) -> list[dict]:
        """Save the next-best postings past the cap, to replace ones that failed."""
        taken = []
        while reserve and len(taken) < count:
            p, verdict = reserve.pop(0)
            pid = save_candidate(p, verdict, job["id"], board_known)
            board_ids.append(pid)
            dropped["over max_results"] -= 1
            if not dropped["over max_results"]:
                del dropped["over max_results"]
            taken.append(postings.get(pid))
        return taken

    # posting_ids come back best match first, so "top N" means the strongest N. Ones already
    # scored are this job's own, from a run a plan limit interrupted: they count toward N.
    saved = [p for i in board_ids if (p := postings.get(i))]
    already_done = [p["id"] for p in saved if p["fit_score"] is not None]
    to_score = [p for p in saved if p["fit_score"] is None]
    target = len(saved) if ai_score < 0 else min(ai_score, max_results)
    outcome = ScoringOutcome()
    remaining = target - len(already_done)
    if remaining > 0 and to_score:
        outcome = score_to_target(
            to_score,
            take_reserve,
            remaining,
            get_model(),
            profile,
            spend,
            job["id"],
            log,
            params.get("notes") or "",
        )
    stopped_early = outcome.stopped_for_budget
    used_scoring = bool(already_done or outcome.scored or outcome.failed)
    web_error = None

    if beyond:
        if spend.cost_usd >= _budget():
            stopped_early = True
        else:
            kinds = " and ".join(
                {"internship": "internships", "research": "research positions"}[k]
                for k in criteria.kinds
            )
            base_prompt = (
                f"Search the web for {kinds} for this student that the big job boards miss: "
                "company career pages, undergraduate research programs, REUs, lab openings "
                f"and summer fellowships in {', '.join(criteria.fields)}"
                f"{' for ' + criteria.term if criteria.term else ''}. "
                + (
                    f"Check these first: {', '.join(criteria.include_companies)}. "
                    if criteria.include_companies
                    else ""
                )
                + (
                    f"Skip these: {', '.join(criteria.exclude_companies)}. "
                    if criteria.exclude_companies
                    else ""
                )
                + f"Notes from the user: {params.get('notes') or 'none'}. Prefer official "
                "pages. Save each real, currently open opportunity with save_posting (with its "
                "url). Include the recruiting term only when stated by the source. Skip anything you can't verify is open."
            )
            tool = make_save_posting(
                log,
                job["id"],
                "web",
                tuple(profile.resumes),
                limit=web_cap,
                requested_term=criteria.term,
                board_ids=board_ids,
            )
            # One follow-up if it comes back short; not a loop, since each run is a full
            # web search and it may simply be all there is.
            for attempt in range(2):
                have = [p for i in dict.fromkeys(log.new) if (p := postings.get(i))]
                still_needed = web_cap - len(have)
                if attempt and (not still_needed or spend.cost_usd >= _budget()):
                    stopped_early = stopped_early or bool(still_needed)
                    break
                already = (
                    f" Already saved, don't repeat these: {'; '.join(_label(p) for p in have)}."
                    if have
                    else ""
                )
                try:
                    result = get_model().run(
                        system_prompt(profile),
                        f"{base_prompt} Save at most {still_needed}.{already}",
                        [tool],
                        web_search=8,
                        web_fetch=6,
                    )
                except SubscriptionLimit:
                    raise
                except LLMError as e:
                    web_error = str(e)
                    break
                spend.add(result.usage)

    from_web = list(dict.fromkeys(log.new))
    web_known = set(log.already_known) - set(from_web)
    web_enriched = web_known & log.newly_scored
    if web_error and not (outcome.scored or already_done or from_web or web_enriched):
        raise LLMError(web_error)  # nothing worked: fail the job and say why
    web_unscored = sum(not _has_score(i) for i in from_web)
    scored = sorted(
        {i for i in [*already_done, *outcome.scored, *from_web, *web_enriched] if _has_score(i)}
    )
    board_scored = len(already_done) + len(outcome.scored)
    unscored = sum(not _has_score(i) for i in board_ids)
    skipped = dropped.get("already scored", 0)

    low = [
        pid
        for pid in set(log.saved)
        if (p := postings.get(pid))
        and p["prestige"] is not None
        and p["prestige"] < int(params.get("min_prestige", profile.min_prestige))
    ]
    logger.info(
        "discover job {}: saved {}, scored {}, used AI: {}",
        job["id"],
        len(board_ids),
        len(scored),
        bool(used_scoring or beyond),
    )
    return {
        "summary": _search_summary(
            max_results,
            number_given,
            web_cap,
            target,
            len(board_ids),
            board_scored,
            outcome,
            skipped,
            found["errors"],
            beyond,
            len(from_web),
            web_unscored,
            web_error,
            stopped_early,
            len(board_known),
            len(web_known),
            len(web_enriched),
            dropped.get("duplicate listing", 0),
            len(log.errors),
        ),
        "requested": max_results,
        "from_job_boards": len(board_ids),
        "from_web": len(from_web),
        "web_already_known": len(web_known),
        "web_existing_newly_scored": len(web_enriched),
        "new_postings": len(set(board_ids) - board_known) + len(from_web),
        "existing_postings": len(
            board_known | (web_known - set(board_ids)) | set(found["skipped_ids"])
        ),
        "newly_scored": len(set(outcome.scored) | log.newly_scored),
        "scoring_failures": len(outcome.failed),
        "skipped_already_scored": skipped,
        "scored": scored,
        "unscored": unscored,
        "failed": outcome.failed,
        "replacements": [i for i in outcome.replacements if i in outcome.scored],
        "used_ai": bool(used_scoring or beyond),
        "below_min_prestige": sorted(low),
        "dropped": dropped,
        "errors": found["errors"] + log.errors,
        "stopped_early_for_budget": stopped_early,
    }
