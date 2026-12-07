"""The dashboard memory page: list, inspect, edit, forget and export."""

import pytest
from fastapi.testclient import TestClient

from jarvie.dashboard import create_app
from jarvie.memory import store, web


@pytest.fixture
def client(temp_db):
    return TestClient(create_app(), base_url="http://127.0.0.1:7861", follow_redirects=False)


def add(summary: str, kind: str = "fact", **kwargs) -> int:
    return store.save(kind, summary, sources=[store.Source("voice", f"said: {summary}")], **kwargs)


def edit(client: TestClient, memory_id: int, revision: int, summary: str):
    data = {"revision": revision, "summary": summary}
    return client.post(f"/memory/{memory_id}/edit", data=data)


def flag(client: TestClient, memory_id: int, revision: int, value: str, summary: str = ""):
    data = {"revision": revision, "sensitive": value, "summary": summary}
    return client.post(f"/memory/{memory_id}/sensitive", data=data)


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
    memory_id = store.save(
        "fact", "likes green tea", sources=[store.Source("voice", "I always brew sencha")]
    )
    assert "I always brew sencha" in client.get(f"/memory/{memory_id}").text
    assert edit(client, memory_id, 1, "likes oolong").status_code == 303

    page = client.get(f"/memory/{memory_id}").text
    assert "dashboard · " in page and "likes oolong" in page
    assert "replaced by revision 2" in page and "likes green tea" in page
    assert store.get(memory_id).sources[0].origin == "dashboard"


def test_sensitive_flag_is_set_and_cleared(client):
    memory_id = add("text")
    assert flag(client, memory_id, 1, "true").status_code == 303
    assert store.get(memory_id).sensitive
    assert flag(client, memory_id, 2, "false").status_code == 303
    memory = store.get(memory_id)
    assert (memory.sensitive, memory.revision, len(memory.sources)) == (False, 3, 1)


def test_toggle_keeps_an_unsaved_draft_without_saving_it(client):
    memory_id = add("first")

    reply = flag(client, memory_id, 1, "true", " <b>draft</b>\r\nmore ")

    assert reply.status_code == 200
    assert "Your summary edit is not saved yet." in reply.text
    assert ">&lt;b&gt;draft&lt;/b&gt;\nmore</textarea>" in reply.text
    assert 'name="revision" value="2"' in reply.text
    memory = store.get(memory_id)
    assert (memory.summary, memory.sensitive, memory.revision) == ("first", True, 2)
    assert flag(client, memory_id, 2, "false", "first").status_code == 303


def test_stale_toggle_keeps_the_draft_collapsed_and_changes_nothing(client):
    memory_id = add("first")
    store.set_sensitive(memory_id, True, expected_revision=1)
    before = store.get(memory_id)

    reply = flag(client, memory_id, 1, "false", "mine")

    assert reply.status_code == 409
    assert "Conflict" in reply.text
    assert "click to show</summary><pre>mine</pre></details>" in reply.text
    assert ">first</textarea>" in reply.text
    assert store.get(memory_id) == before


def test_write_landing_during_a_save_conflicts(client, monkeypatch):
    memory_id = add("first")
    real_correct = store.correct

    def raced(mid: int, *args, **kwargs) -> int:
        store.set_sensitive(mid, True, expected_revision=1)
        return real_correct(mid, *args, **kwargs)

    monkeypatch.setattr(store, "correct", raced)
    assert edit(client, memory_id, 1, "mine").status_code == 409
    memory = store.get(memory_id)
    assert (memory.summary, memory.revision) == ("first", 2)


def test_stale_edit_conflicts_and_changes_nothing(client):
    memory_id = add("first")
    store.correct(memory_id, "second", expected_revision=1, source=store.Source("voice", "second"))
    before = store.get(memory_id)

    reply = edit(client, memory_id, 1, "mine")

    assert reply.status_code == 409
    assert "Conflict" in reply.text
    assert "click to show</summary><pre>mine</pre></details>" in reply.text
    assert flag(client, memory_id, 1, "true").status_code == 409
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


@pytest.mark.parametrize("change", ["correct", "forget"])
def test_export_stays_consistent_when_a_write_lands_midway(client, monkeypatch, change):
    memory_id = add("before")
    real_revisions = web._revisions

    def raced(mid: int) -> list[dict]:
        if change == "forget":
            store.forget(mid)
        else:
            source = store.Source("voice", "after")
            store.correct(mid, "after", expected_revision=1, source=source)
        return real_revisions(mid)

    monkeypatch.setattr(web, "_revisions", raced)
    memories = client.post("/memory/export").json()["memories"]

    expected = [] if change == "forget" else [(memory_id, "before", [])]
    assert [(m["id"], m["summary"], m["revisions"]) for m in memories] == expected


@pytest.mark.parametrize(
    "path", ["/memory/export", "/memory/1/edit", "/memory/1/sensitive", "/memory/1/forget"]
)
def test_cross_origin_posts_are_refused(client, path):
    add("keep")
    reply = client.post(
        path,
        data={"revision": 1, "summary": "changed", "sensitive": "true", "confirmed": "yes"},
        headers={"origin": "http://evil.example"},
    )
    assert reply.status_code == 403
    assert (store.get(1).summary, store.get(1).revision) == ("keep", 1)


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
