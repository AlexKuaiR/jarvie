from datetime import date, timedelta

import pytest

from jarvie.career import postings

pytestmark = pytest.mark.usefixtures("temp_db")


def add_posting(**overrides) -> int:
    fields = {
        "company": "Acme Bio",
        "title": "ML Intern",
        "source": "greenhouse",
        "url": "https://boards.greenhouse.io/acme/jobs/1",
        "fields": ["machine learning", "biotech"],
        "paid": True,
        "fit_score": 0.8,
    }
    fields.update(overrides)
    return postings.save(**fields)


def test_save_and_get_round_trips_lists_and_flags():
    pid = add_posting(skills=["python", "pytorch"], process=["oa", "essays"], prestige=4)
    p = postings.get(pid)
    assert p["fields"] == ["machine learning", "biotech"]
    assert p["skills"] == ["python", "pytorch"]
    assert p["process"] == ["oa", "essays"]
    assert p["paid"] is True
    assert p["prestige"] == 4
    assert p["status"] is None
    assert p["has_coffee_chat"] is False


def test_same_url_updates_without_erasing_other_fields():
    pid = add_posting(location="Berkeley, CA")
    again = postings.save(
        company="Acme Bio",
        title="ML Intern",
        source="greenhouse",
        url="https://boards.greenhouse.io/acme/jobs/1",
        fit_score=0.9,
    )
    assert again == pid
    p = postings.get(pid)
    assert p["fit_score"] == 0.9
    assert p["location"] == "Berkeley, CA"


def test_postings_without_url_are_separate():
    a = postings.save(company="Lab A", title="RA", source="handshake", kind="research")
    b = postings.save(company="Lab A", title="RA", source="handshake", kind="research")
    assert a != b


@pytest.mark.parametrize(
    "bad",
    [{"kind": "job"}, {"prestige": 6}, {"ownership": 0}, {"salary": 10}, {"company": ""}],
)
def test_save_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        add_posting(**bad)


def test_search_filters_and_sorts():
    ml = add_posting(fit_score=0.5)
    deadline = (date.today() + timedelta(days=7)).isoformat()
    bio = add_posting(
        url="https://x/2", fields=["biology"], kind="research", fit_score=0.9, deadline=deadline
    )
    swe = add_posting(url="https://x/3", fields=["software engineering"], fit_score=None)

    assert [p["id"] for p in postings.search()] == [bio, ml, swe]  # unscored last
    assert [p["id"] for p in postings.search(field="biology")] == [bio]
    assert [p["id"] for p in postings.search(kind="research")] == [bio]
    assert [p["id"] for p in postings.search(min_fit=0.6)] == [bio]
    assert [p["id"] for p in postings.search(sort="deadline")][0] == bio

    postings.set_status(ml, "applied")
    assert [p["id"] for p in postings.search(status="applied")] == [ml]
    assert {p["id"] for p in postings.search(status="none")} == {bio, swe}

    with pytest.raises(ValueError):
        postings.search(sort="random")


def test_status_history_and_summary():
    pid = add_posting()
    postings.set_status(pid, "applied")
    postings.set_status(pid, "oa", note="HackerRank due Friday")
    postings.set_status(pid, "interviewing")
    assert postings.get(pid)["status"] == "interviewing"
    assert [e["status"] for e in postings.history(pid)] == ["applied", "oa", "interviewing"]
    assert postings.history(pid)[1]["note"] == "HackerRank due Friday"

    assert postings.set_coffee_chat(pid) is True
    summary = postings.pipeline_summary()
    assert summary["by_status"]["interviewing"] == 1
    assert summary["by_status"]["rejected"] == 0
    assert summary["coffee_chats"] == 1


def test_set_status_validates():
    pid = add_posting()
    with pytest.raises(ValueError):
        postings.set_status(pid, "ghosted")
    with pytest.raises(ValueError):
        postings.set_status(999, "applied")
    assert postings.set_coffee_chat(pid) is False  # no application yet


def test_search_by_company_or_title():
    caci = add_posting(company="CACI", title="Software Engineer Intern", url="https://c/1")
    caci2 = add_posting(company="CACI", title="Software Development Intern", url="https://c/2")
    quant = add_posting(company="Jane Street", title="Quant Trading Intern", url="https://j/1")
    add_posting()  # Acme
    assert {p["id"] for p in postings.search(query="caci")} == {caci, caci2}
    assert [p["id"] for p in postings.search(query="QUANT")] == [quant]  # title, any case
    postings.set_status(caci, "applied")
    assert [p["id"] for p in postings.search(query="caci", status="none")] == [caci2]
    assert postings.search(query="  ") == postings.search()  # blank means no filter


@pytest.mark.parametrize(
    "said",
    [
        "NVIDIA Ignite SWE internship",
        "the NVIDIA Ignite Suite one",  # speech-to-text heard "SWE" as "Suite"
        "Ignite software engineering",
        "nvidia ignite",
    ],
)
def test_spoken_names_find_the_posting(said):
    ignite = add_posting(
        company="NVIDIA", title="2027 Ignite Internships: Software Engineering", url="https://n/1"
    )
    add_posting(company="NVIDIA", title="PhD Research Intern - Embodied Agents", url="https://n/2")
    add_posting(company="Ignite Labs", title="Marketing Intern", url="https://i/1")
    assert [p["id"] for p in postings.search(query=said)] == [ignite]


def test_short_abbreviations_match_whole_words():
    mle = add_posting(company="Acme", title="Machine Learning Engineer Intern", url="https://a/2")
    add_posting(company="Acme", title="HTML Email Developer Intern", url="https://a/3")
    assert [p["id"] for p in postings.search(query="acme ML")] == [mle]


def test_old_schema_preserves_application_and_allows_reused_url(temp_db):
    import sqlite3

    from jarvie.career.schema import CAREER_SCHEMA

    with sqlite3.connect(temp_db) as conn:
        conn.executescript(CAREER_SCHEMA.replace("url TEXT,\n    terms TEXT,", "url TEXT UNIQUE,"))
        conn.execute("""INSERT INTO postings (company,title,source,url,found_at)
                        VALUES ('Acme','Summer 2026 Intern','web','https://example.org','2026-01-01')""")
        conn.execute("""INSERT INTO applications (posting_id,status,has_coffee_chat,created_at,updated_at)
                        VALUES (1,'applied',0,'2026-01-02','2026-01-02')""")
    assert postings.get(1)["terms"] == ["Summer 2026"]
    assert (
        postings.save("Acme", "Intern", "web", url="https://example.org", terms=["Summer 2026"])
        == 1
    )
    new = postings.save("Acme", "Intern", "web", url="https://example.org", terms=["Summer 2027"])
    assert new != 1 and postings.get(new)["status"] is None
    assert postings.get(1)["status"] == "applied"
    assert (
        postings.save("Acme", "Intern", "web", url="https://example.org", terms=["summer 2027"])
        == new
    )
