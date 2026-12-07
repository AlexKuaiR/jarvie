"""The dashboard memory page: list, inspect, edit, forget and export."""

import pytest
from fastapi.testclient import TestClient

from jarvie.dashboard import create_app
from jarvie.memory import store


@pytest.fixture
def client(temp_db):
    return TestClient(create_app(), base_url="http://127.0.0.1:7861", follow_redirects=False)


def add(summary: str, kind: str = "fact", **kwargs) -> int:
    return store.save(kind, summary, sources=[store.Source("voice", f"said: {summary}")], **kwargs)


def edit(client: TestClient, memory_id: int, revision: int, summary: str, **extra):
    data = {"revision": revision, "summary": summary, **extra}
    return client.post(f"/memory/{memory_id}/edit", data=data)


def test_list_search_and_filters(client):
    add("likes oolong", "preference")
    add("lives in Taipei")
    add("takes medication", sensitive=True)

    page = client.get("/memory").text
    assert "likes oolong" in page and "lives in Taipei" in page
    assert "<summary>Sensitive memory: click to show</summary>takes medication</details>" in page

    for params, shown in [
        ({"q": "oolong"}, "likes oolong"),
        ({"kind": "preference"}, "likes oolong"),
        ({"sensitive": "yes"}, "takes medication"),
        ({"q": "medication"}, "takes medication"),
    ]:
        page = client.get("/memory", params=params).text
        assert shown in page and "lives in Taipei" not in page
    assert "takes medication" not in client.get("/memory", params={"sensitive": "no"}).text


def test_inspect_shows_sources_and_revisions(client):
    memory_id = add("likes green tea")
    assert edit(client, memory_id, 1, "likes oolong").status_code == 303

    page = client.get(f"/memory/{memory_id}").text
    assert "dashboard · " in page and "likes oolong" in page
    assert "replaced by revision 2" in page and "likes green tea" in page
    assert store.get(memory_id).sources[0].origin == "dashboard"


def test_edit_summary_and_sensitive_together(client):
    memory_id = add("old")
    assert edit(client, memory_id, 1, "new", sensitive="true").status_code == 303
    memory = store.get(memory_id)
    assert (memory.summary, memory.sensitive, memory.revision) == ("new", True, 3)

    assert edit(client, memory_id, 3, "new").status_code == 303  # unchecked box: flag only
    memory = store.get(memory_id)
    assert (memory.sensitive, memory.revision, len(memory.sources)) == (False, 4, 1)


def test_stale_edit_conflicts_and_changes_nothing(client):
    memory_id = add("first")
    store.correct(memory_id, "second", expected_revision=1, source=store.Source("voice", "second"))
    before = store.get(memory_id)

    reply = edit(client, memory_id, 1, "mine", sensitive="true")

    assert reply.status_code == 409
    assert "Conflict" in reply.text and "mine" in reply.text
    assert store.get(memory_id) == before


def test_forget_needs_confirmation_then_removes(client):
    memory_id = add("forget me")
    assert client.post(f"/memory/{memory_id}/forget").status_code == 400
    assert store.get(memory_id).summary == "forget me"

    reply = client.post(f"/memory/{memory_id}/forget", data={"confirmed": "yes"})

    assert reply.status_code == 303
    assert "forget me" not in client.get("/memory").text
    assert "forget me" not in client.get("/memory", params={"q": "forget"}).text
    assert "Run cleanup again" in client.get("/memory", params={"status": "forgotten"}).text
    assert client.get(f"/memory/{memory_id}").status_code == 303


def test_blocked_cleanup_is_shown_as_pending_with_retry(client, monkeypatch):
    memory_id = add("secret")
    real_forget = store.forget

    def blocked(mid: int) -> bool:
        real_forget(mid)
        return False

    monkeypatch.setattr(store, "forget", blocked)
    page = client.post(f"/memory/{memory_id}/forget", data={"confirmed": "yes"}).text
    assert "Forgotten; cleanup pending" in page and "Retry cleanup" in page
    assert "secret" not in page

    monkeypatch.setattr(store, "forget", real_forget)
    retry = client.post(f"/memory/{memory_id}/forget", data={"confirmed": "yes"})
    assert retry.status_code == 303


def test_export_is_post_only_json_with_sources_and_revisions(client):
    memory_id = add("before", sensitive=True)
    store.correct(memory_id, "after", expected_revision=1, source=store.Source("voice", "after"))
    store.forget(add("gone"))

    assert client.get("/memory/export").status_code != 200
    reply = client.post("/memory/export")

    assert "attachment" in reply.headers["content-disposition"]
    [memory] = reply.json()["memories"]
    assert memory["summary"] == "after"
    assert memory["sources"][0]["excerpt"] == "after"
    assert memory["revisions"][0]["prior_summary"] == "before"


@pytest.mark.parametrize("path", ["/memory/export", "/memory/1/edit", "/memory/1/forget"])
def test_cross_origin_posts_are_refused(client, path):
    add("keep")
    reply = client.post(
        path,
        data={"revision": 1, "summary": "changed", "confirmed": "yes"},
        headers={"origin": "http://evil.example"},
    )
    assert reply.status_code == 403
    assert store.get(1).summary == "keep"


def test_memory_text_is_escaped(client):
    memory_id = add("<script>alert(1)</script>")
    store.correct(
        memory_id,
        "<img src=x>",
        expected_revision=1,
        source=store.Source("voice", "</pre><b>hi</b>"),
    )
    for page in (client.get("/memory").text, client.get(f"/memory/{memory_id}").text):
        assert "<img src=x>" not in page and "&lt;img src=x&gt;" in page
        assert "<script>" not in page and "<b>hi</b>" not in page
