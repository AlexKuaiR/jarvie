"""The dashboard refuses state-changing requests that come from other sites or other hostnames."""

import pytest
from fastapi.testclient import TestClient

from jarvie import jobs
from jarvie.dashboard import create_app

GOOD_ORIGINS = ["http://127.0.0.1:7861", "http://localhost:7861"]


def make_client(base_url: str = "http://127.0.0.1:7861", **kwargs) -> TestClient:
    app = create_app(**kwargs)
    app.post("/_probe")(lambda: {"ran": True})  # stands in for any route added later
    app.put("/_probe")(lambda: {"ran": True})
    app.delete("/_probe")(lambda: {"ran": True})
    app.patch("/_probe")(lambda: {"ran": True})
    app.api_route("/_probe", methods=["GET", "HEAD", "OPTIONS"])(lambda: {"ran": True})
    return TestClient(app, base_url=base_url)


@pytest.mark.parametrize("host", ["127.0.0.1:7861", "localhost:7861", "LOCALHOST:7861"])
def test_valid_host_without_origin_or_referer_is_allowed(host):
    assert make_client().post("/_probe", headers={"host": host}).json() == {"ran": True}


@pytest.mark.parametrize(
    "host", ["evil.example", "evil.example:7861", "127.0.0.1", "127.0.0.1:8000", "testserver"]
)
def test_other_host_is_forbidden(host):
    # DNS rebinding: the browser sends the attacker's hostname even though the socket is local.
    assert make_client().post("/_probe", headers={"host": host}).status_code == 403


@pytest.mark.parametrize("origin", GOOD_ORIGINS)
def test_allowed_origin_passes(origin):
    client = make_client(base_url=origin)  # Host and Origin match, as a browser sends them
    assert client.post("/_probe", headers={"origin": origin}).status_code == 200


@pytest.mark.parametrize(
    "origin",
    ["https://evil.example", "null", "http://127.0.0.1:7862", "https://127.0.0.1:7861", ""],
)
def test_other_origin_is_forbidden(origin):
    assert make_client().post("/_probe", headers={"origin": origin}).status_code == 403


def test_origin_wins_over_referer():
    headers = {"origin": "https://evil.example", "referer": "http://localhost:7861/jobs"}
    assert make_client().post("/_probe", headers=headers).status_code == 403


@pytest.mark.parametrize("origin", GOOD_ORIGINS)
def test_good_referer_without_origin_passes(origin):
    headers = {"referer": f"{origin}/jobs?x=1"}
    assert make_client().post("/_probe", headers=headers).status_code == 200


@pytest.mark.parametrize(
    "referer",
    ["https://evil.example/page", "http://127.0.0.1:7861.evil.example/", "garbage", "http://[::1/"],
)
def test_bad_referer_without_origin_is_forbidden(referer):
    assert make_client().post("/_probe", headers={"referer": referer}).status_code == 403


@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
def test_every_unsafe_method_is_guarded(method):
    client = make_client()
    bad = {"origin": "https://evil.example"}
    assert getattr(client, method)("/_probe", headers=bad).status_code == 403
    assert getattr(client, method)("/_probe").status_code == 200


def test_get_head_options_are_not_checked():
    # A probe route keeps this off the real database and calendar.
    client = make_client()
    bad = {"host": "evil.example", "origin": "https://evil.example"}
    for method in ("GET", "HEAD", "OPTIONS"):
        assert client.request(method, "/_probe", headers=bad).status_code == 200


def test_real_post_route_is_blocked_before_it_runs(temp_db):
    with jobs.connect() as conn:
        job_id = jobs.insert(conn, "find_contacts")
    jobs.fail(job_id, "boom")
    reply = make_client().post(
        f"/jobs/{job_id}/retry",
        headers={"origin": "http://evil.example"},
        follow_redirects=False,
    )
    assert reply.status_code == 403
    assert jobs.get(job_id)["status"] == "failed"


def test_testserver_host_is_rejected_by_default_but_can_be_allowed():
    assert make_client("http://testserver").post("/_probe").status_code == 403
    client = make_client("http://testserver", allowed_hosts=("testserver",))
    assert client.post("/_probe").status_code == 200
    assert client.post("/_probe", headers={"origin": "http://testserver"}).status_code == 200
    assert client.post("/_probe", headers={"origin": GOOD_ORIGINS[0]}).status_code == 403
