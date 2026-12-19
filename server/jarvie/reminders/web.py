from fastapi import FastAPI, Form, Request

from .. import jobs
from ..dashboard import NAV, back, render
from . import store, tools


def add_routes(app: FastAPI) -> None:
    NAV.append(("/reminders", "Reminders"))

    @app.get("/reminders")
    def page(request: Request, error: str | None = None):
        return render(
            request,
            "reminders.html",
            "/reminders",
            rows=store.list_reminders(),
            worker_running=jobs.worker_running(),
            error=error,
        )

    @app.post("/reminders")
    def create(
        message: str = Form(),
        kind: str = Form(),
        at: str = Form(""),
        seconds: int | None = Form(None),
        repeat: str = Form(""),
        source_type: str = Form(""),
        source_id: str = Form(""),
        offset_minutes: int = Form(0),
    ):
        try:
            tools.create(
                message,
                kind,
                at or None,
                seconds,
                repeat or None,
                source_type or None,
                source_id or None,
                offset_minutes,
            )
        except ValueError as exc:
            return back("/reminders", str(exc))
        return back("/reminders")

    @app.post("/reminders/{reminder_id}/{action}")
    def change(
        reminder_id: int,
        action: str,
        revision: int = Form(),
        message: str | None = Form(None),
        at: str = Form(""),
        minutes: int | None = Form(None),
    ):
        try:
            tools.change(action, reminder_id, revision, message, at or None, minutes)
        except ValueError as exc:
            return back("/reminders", str(exc))
        return back("/reminders")
