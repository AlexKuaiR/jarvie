"""Fetch the job boards on your watchlist, filter, and save what fits. No model, no API key.

Run from server/:  .venv/bin/python -m jarvie.career.ingest
"""

import asyncio
from collections import Counter

import httpx
from loguru import logger

from ..storage import loads
from . import postings
from .filters import Criteria, find_deadline, judge, relevance
from .profile import CareerProfile, load
from .sources import fetch_all


def criteria_from(profile: CareerProfile, brief: dict | None = None) -> Criteria:
    """The profile's settings, with any answers from a search brief taking precedence."""
    brief = brief or {}
    return Criteria(
        graduation=profile.graduation,
        window_months=profile.graduation_window_months,
        fields=brief.get("fields") or profile.fields,
        kinds=brief.get("kinds") or profile.kinds,
        locations=brief["locations"] if "locations" in brief else profile.locations,
        paid_only=brief.get("paid_only", profile.paid_only),
        term=brief.get("term", ""),
        include_companies=brief.get("include_companies", []),
        exclude_companies=brief.get("exclude_companies", []),
    )


def save_candidate(p, verdict, job_id: int | None = None, known: set[int] | None = None) -> int:
    """Save one job-board posting that passed the filters. If the job is already saved from
    another board, reuse that row, filling in the description if it had none."""
    same = postings.find_same_role(p.company, p.title, p.location or None, p.url, p.terms)
    if same and known is not None and (job_id is None or same["found_by_job"] != job_id):
        known.add(same["id"])
    if same and same["url"] != p.url:
        fill = {"raw_text": p.text[:20000]} if p.text and not same["has_text"] else {}
        if p.terms and not loads(same["terms"], []):
            fill["terms"] = p.terms
        postings.update(same["id"], **fill, **({"found_by_job": job_id} if job_id else {}))
        return same["id"]
    # Only pass a deadline when the text states one, so a re-fetch never erases one.
    deadline = find_deadline(p.text)
    return postings.save(
        company=p.company,
        title=p.title,
        source=p.source,
        url=p.url,
        **({"terms": p.terms} if p.terms else {}),
        ats=p.ats,
        kind=verdict.kind,
        location=p.location or None,
        fields=verdict.fields,
        paid=verdict.paid,
        raw_text=p.text[:20000] or None,
        found_by_job=job_id,
        **({"deadline": deadline} if deadline else {}),
    )


def _one_per_job(kept: list) -> tuple[list, int]:
    """Drop the same job listed on two boards, keeping the better rank but the company's own
    board's listing: Simplify links often go to sites the apply assistant can't fill."""
    unique: list = []
    dropped = 0
    for p, verdict in kept:
        key = postings.role_key(p.company, p.title)
        for i, (other, _) in enumerate(unique):
            if (
                postings.role_key(other.company, other.title) == key
                and postings.same_place(other.location, p.location)
                and postings.compatible(other.terms, p.terms)
            ):
                dropped += 1
                if other.source == "simplify" and p.source != "simplify":
                    unique[i] = (p, verdict)
                break
        else:
            unique.append((p, verdict))
    return unique, dropped


async def ingest(
    profile: CareerProfile,
    criteria: Criteria,
    client: httpx.AsyncClient | None = None,
    max_results: int | None = None,
    job_id: int | None = None,
    skip_scored: bool = False,
) -> dict:
    """Fetch, filter and save. Returns the saved posting ids and why the rest were dropped.

    skip_scored leaves out postings scored by an earlier job, so they don't use up the cap.
    "reserve" holds the ranked candidates past the cap, unsaved, to replace ones that fail.
    """
    raw, errors = await fetch_all(profile.watchlist, client)
    dropped: Counter[str] = Counter()
    kept = []
    for p in raw:
        if not p.terms:
            p.terms = postings.title_terms(p.title)
        verdict = judge(p, criteria)
        if verdict.keep:
            kept.append((p, verdict))
        else:
            dropped[verdict.reason] += 1
    # Strongest first, so a cap keeps the best matches rather than whatever came first.
    kept.sort(key=lambda pv: relevance(pv[0], pv[1], criteria), reverse=True)
    kept, duplicates = _one_per_job(kept)
    if duplicates:
        dropped["duplicate listing"] += duplicates
    skipped_ids = set()
    if skip_scored:
        urls = {}
        roles = {}
        for row in postings.scored_listings(job_id):
            terms = loads(row["terms"], [])
            if row["url"]:
                urls.setdefault(row["url"], []).append((row["id"], terms))
            key = postings.role_key(row["company"], row["title"])
            roles.setdefault(key, []).append((row["id"], row["location"], terms))

        def already_scored(p) -> bool:
            places = roles.get(postings.role_key(p.company, p.title), [])
            for pid, terms in urls.get(p.url, []):
                if postings.compatible(p.terms, terms):
                    skipped_ids.add(pid)
                    return True
            for pid, place, terms in places:
                if postings.same_place(p.location, place) and postings.compatible(p.terms, terms):
                    skipped_ids.add(pid)
                    return True
            return False

        fresh = [(p, v) for p, v in kept if not already_scored(p)]
        if len(fresh) < len(kept):
            dropped["already scored"] += len(kept) - len(fresh)
        kept = fresh
    reserve = []
    if max_results is not None and len(kept) > max_results:
        dropped["over max_results"] += len(kept) - max_results
        reserve = kept[max_results:]
        kept = kept[:max_results]
    known = set()
    saved = [save_candidate(p, verdict, job_id, known) for p, verdict in kept]
    postings.fill_deadlines()  # also catches older postings saved before this existed
    summary = {
        "fetched": len(raw),
        "saved": len(saved),
        "posting_ids": saved,
        "dropped": dict(dropped),
        "errors": errors,
    }
    logger.info("career ingest: {}", {k: v for k, v in summary.items() if k != "posting_ids"})
    return {**summary, "reserve": reserve, "known": list(known), "skipped_ids": list(skipped_ids)}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Fetch your watchlist's job boards and save fits.")
    parser.add_argument("--max", type=int, default=100, help="most postings to save (best first)")
    parser.add_argument("--term", default="", help='only this term, e.g. "Summer 2027"')
    args = parser.parse_args()
    profile = load()
    criteria = criteria_from(profile, {"term": args.term} if args.term else None)
    summary = asyncio.run(ingest(profile, criteria, max_results=args.max))
    print(f"fetched {summary['fetched']}, saved {summary['saved']}")
    for reason, n in sorted(summary["dropped"].items(), key=lambda kv: -kv[1]):
        print(f"  dropped {n}: {reason}")
    for err in summary["errors"]:
        print(f"  error: {err}")


if __name__ == "__main__":
    main()
