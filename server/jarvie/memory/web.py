"""Dashboard page for looking at, correcting, forgetting and exporting memories."""

from contextlib import closing
from dataclasses import asdict
from datetime import datetime
from sqlite3 import Row

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from ..dashboard import NAV, back, render
from ..storage import connect_with
from . import store

STALE = "Conflict: this memory changed since you opened it. Nothing was saved."


def _query(sql: str, *args: object) -> list[Row]:
    """Read what the store has no call for: revision history and forgotten ids."""
    with closing(connect_with(store.MEMORY_SCHEMA)) as conn:
        return conn.execute(sql, args).fetchall()


def _revisions(memory_id: int) -> list[dict]:
    rows = _query(
        "SELECT revision, prior_summary, changed_at, change_source FROM memory_revisions "
        "WHERE memory_id = ? ORDER BY revision DESC",
        memory_id,
    )
    return [dict(r) for r in rows]


def _list_page(
    request: Request,
    *,
    q: str = "",
    kind: str = "",
    status: str = "active",
    sensitive: str = "",
    pending: int | None = None,
    error: str | None = None,
) -> HTMLResponse:
    forgotten, items = [], []
    if status == "forgotten":
        # Only the id and kind survive forgetting, so text search and sensitivity don't apply.
        forgotten = _query(
            "SELECT id, kind, updated_at FROM memories WHERE status = 'forgotten' "
            "AND (? = '' OR kind = ?) ORDER BY id DESC",
            kind,
            kind,
        )
    else:
        if q.strip():
            items = store.search(q, include_sensitive=True, limit=-1)
        else:
            items = store.list(include_sensitive=True)
        items = [
            m
            for m in items
            if (not kind or m.kind == kind)
            and (not sensitive or m.sensitive == (sensitive == "yes"))
        ]
    return render(
        request,
        "memory.html",
        "/memory",
        memory=None,
        items=items,
        forgotten=forgotten,
        kinds=store.KINDS,
        f={"q": q, "kind": kind, "status": status, "sensitive": sensitive},
        pending=pending,
        error=error,
    )


def _detail_page(
    request: Request,
    memory_id: int,
    *,
    error: str | None = None,
    unsaved: str | None = None,
    draft: str | None = None,
    form_revision: int | None = None,
    note: str | None = None,
    status_code: int = 200,
) -> Response:
    try:
        memory = store.get(memory_id)
    except store.MemoryError as e:
        return back("/memory", str(e))
    response = render(
        request,
        "memory.html",
        "/memory",
        memory=memory,
        revisions=_revisions(memory_id),
        unsaved=unsaved,
        draft=draft,
        form_revision=form_revision,
        note=note,
        error=error,
    )
    response.status_code = status_code
    return response


def _normalized(summary: str) -> str:
    return summary.replace("\r\n", "\n").strip()  # browsers submit CRLF line breaks


def add_routes(app: FastAPI) -> None:
    NAV.append(("/memory", "Memory"))

    @app.get("/memory", response_class=HTMLResponse)
    def memory_page(
        request: Request,
        q: str = "",
        kind: str = "",
        status: str = "active",
        sensitive: str = "",
        error: str | None = None,
    ):
        return _list_page(request, q=q, kind=kind, status=status, sensitive=sensitive, error=error)

    @app.post("/memory/export")
    def export():
        memories = []
        for m in store.list(include_sensitive=True):
            # History is read after the list, so drop rows from corrections made in between.
            history = [r for r in _revisions(m.id) if r["revision"] <= m.revision]
            try:
                store.get(m.id)  # a forget in between has already deleted the history
            except store.MemoryError:
                continue
            memories.append({**asdict(m), "revisions": history})
        for m in memories:
            for record in (m, *m["sources"]):
                for key, value in record.items():
                    if isinstance(value, datetime):
                        record[key] = value.isoformat()
        return JSONResponse(
            {"memories": memories},
            headers={
                "Content-Disposition": 'attachment; filename="jarvie-memories.json"',
                "Cache-Control": "no-store",
            },
        )

    @app.get("/memory/{memory_id}", response_class=HTMLResponse)
    def inspect(request: Request, memory_id: int):
        return _detail_page(request, memory_id)

    # Summary and flag are separate routes: each is one store transaction, so a conflict
    # can never leave half an edit saved.
    @app.post("/memory/{memory_id}/edit")
    def edit(request: Request, memory_id: int, revision: int = Form(), summary: str = Form("")):
        text = _normalized(summary)
        try:
            memory = store.get(memory_id)
            if memory.revision != revision:
                raise store.MemoryConflict(STALE)
            if not text:
                return _detail_page(
                    request, memory_id, error="summary can't be empty", status_code=400
                )
            if text != memory.summary:
                source = store.Source("dashboard", text)
                store.correct(memory_id, text, expected_revision=revision, source=source)
        except store.MemoryConflict:
            return _detail_page(request, memory_id, error=STALE, unsaved=text, status_code=409)
        except store.MemoryError as e:
            return back("/memory", str(e))
        return back(f"/memory/{memory_id}")

    @app.post("/memory/{memory_id}/sensitive")
    def set_sensitive(
        request: Request,
        memory_id: int,
        revision: int = Form(),
        sensitive: bool = Form(),
        summary: str = Form(""),
    ):
        # The draft rides along only to be shown again; it is never saved here.
        draft = _normalized(summary)
        try:
            try:
                new_revision = store.set_sensitive(memory_id, sensitive, expected_revision=revision)
            except store.MemoryConflict:
                unsaved = draft if draft and draft != store.get(memory_id).summary else None
                return _detail_page(
                    request, memory_id, error=STALE, unsaved=unsaved, status_code=409
                )
            if draft and draft != store.get(memory_id).summary:
                # The form keeps the toggle's revision, so a later write still conflicts on save.
                return _detail_page(
                    request,
                    memory_id,
                    draft=draft,
                    form_revision=new_revision,
                    note="Sensitivity changed. Your summary edit is not saved yet.",
                )
        except store.MemoryError as e:
            return back("/memory", str(e))
        return back(f"/memory/{memory_id}")

    @app.post("/memory/{memory_id}/forget")
    def forget(request: Request, memory_id: int, confirmed: str = Form("")):
        if confirmed != "yes":
            return _detail_page(
                request, memory_id, error="Tick the box to confirm forgetting.", status_code=400
            )
        try:
            erased = store.forget(memory_id)
        except store.MemoryError as e:
            return back("/memory", str(e))
        # Rendered here, not redirected to, so no link can fake the retry button.
        return back("/memory") if erased else _list_page(request, pending=memory_id)
